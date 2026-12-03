"""Paired 4 KiB re-answer of the 150 native LoCoMo conv-47 evidence packets."""

import argparse
import hashlib
import json
import math
import random
import socket
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import combinations, islice
from pathlib import Path

from dotenv import dotenv_values

from gluomem_bench.bench.adapters import make_adapter
from gluomem_bench.bench.suite_campaign import reader_messages
from gluomem_bench.config import load_config

from . import campaign, metering
from .action_transfer_resume import BoundedActionModel
from .chrono_reader import SECRET_PATH, open_ledger, read_json, rows, sha
from .decision_reader import append
from .scaled_campaign_report import _meter_rows

OUT = Path(__file__).resolve().parents[2] / "autoresearch/scale-261203/native"
ARCHIVE = OUT.parents[3] / "tmp/deepseek-suite-50"
RUN = "dec03-scale-native-locomo-4k"
CAP = 1_500_000
ARMS = {"gluomem": "locomo-human", "mem0": "locomo", "cognee": "locomo"}
DATASET_HASH = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
JUDGE = (
    "Judge whether the prediction conveys the reference answer. Allow equivalent "
    "wording, extra detail and different date formats. Return yes or no.\n"
)
ROUTE = "https://openrouter.ai/api/v1/chat/completions"


def evidence_cap(text):
    lines = []
    total = 0
    for line in text.splitlines(keepends=True):
        total += len(line.encode())
        if total > 4096:
            break
        lines.append(line)
    return "".join(lines)


def freeze():
    cfg = load_config(
        {"dspy.model": "deepseek-flash", "benchmark.datasets_dir": str(ARCHIVE / "data")}
    )
    adapter = make_adapter("locomo", cfg)
    adapter.verify()
    if adapter.sha != DATASET_HASH:
        raise ValueError("Original LoCoMo dataset hash changed")
    samples = {str(s.id): s for s in adapter.load() if s.conv_id == "conv-47"}
    if len(samples) != 150:
        raise ValueError("Original LoCoMo roster changed")
    entries, jobs, archive_hashes = [], {}, {}
    for arm, variant in ARMS.items():
        root = ARCHIVE / "native-comparison" / arm / "conv-47" / variant
        receipts = rows(root / "reader-evidence.jsonl")
        old = {str(r["id"]): r for r in rows(root / "qa.jsonl")}
        state = read_json(root / "result.json")
        if (
            state["status"] != "complete"
            or state["dataset_sha256"] != DATASET_HASH
            or old.keys() != samples.keys()
            or len(receipts) != len(samples)
            or {str(r["id"]) for r in receipts} != samples.keys()
        ):
            raise ValueError("Prior matched native roster changed")
        archive_hashes[arm] = {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("reader-evidence.jsonl", "qa.jsonl", "result.json")
        }
        for row in receipts:
            ident = str(row["id"])
            sample = samples[ident]
            text = row["evidence"]
            if len(text.encode()) != old[ident]["visible_bytes"] or len(text.encode()) > 8192:
                raise ValueError("Archived native evidence differs from original measured size")
            packet = evidence_cap(text)
            messages = reader_messages(sample.reader_question, packet)
            request = sha([ident, arm, messages])
            jobs[request] = sample, messages
            entries.append(
                dict(
                    id=ident,
                    arm=arm,
                    request=request,
                    category=sample.category_name,
                    bytes=len(packet.encode()),
                    truncated=packet != text,
                    old_score=old[ident]["score"],
                    packet_sha=sha(packet),
                )
            )
    manifest = dict(
        benchmark="locomo",
        history="conv-47",
        n=150,
        max_evidence_bytes=4096,
        dataset_sha256=DATASET_HASH,
        model=campaign.STUDENT,
        data_collection="deny",
        archive_hashes=archive_hashes,
        cap_microusd=CAP,
        entries=entries,
        judge_sha=sha(JUDGE),
        reader_tokens=512,
        judge_tokens=256,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "freeze.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("Native replay freeze changed")
    if not path.exists():
        campaign.write_json(path, manifest)
    return manifest, jobs


def transport(url, body, key):
    if (
        url != ROUTE
        or body["model"] != campaign.STUDENT
        or body["provider"]["data_collection"] != "deny"
        or body["max_tokens"] not in (512, 256)
    ):
        raise ValueError("Unexpected reader or judge route")
    return metering.post_json(url, body, key)


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * 0.95) - 1] if ordered else None


def acquire(plan, jobs):
    socket.getaddrinfo("openrouter.ai", 443)
    target = OUT / "grades.jsonl"
    known = {r["request"] for r in rows(target)}
    ledger = open_ledger(sha(plan), RUN, CAP)
    previous = _meter_rows(campaign.DEFAULT_LEDGER, (RUN,))
    touched = {hashlib.sha256(sig.encode()).hexdigest() for sig in known}
    if any(r["actual"] is None or r["candidate_hash"] not in touched for r in previous):
        raise ValueError("Unmatched or pending receipts in native replay")
    student = BoundedActionModel(
        role="student",
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        client=transport,
        ledger=ledger,
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
    )

    def evaluate(request):
        sample, messages = jobs[request]
        ident = str(sample.id)
        try:
            with metering.trace_scope("scale-native.answer", case_id=ident, candidate=request):
                answer = student(messages, max_output_tokens=512)
            prompt = JUDGE + json.dumps(
                dict(question=sample.question, reference=sample.gold, prediction=answer)
            )
            with metering.trace_scope("scale-native.grade", case_id=ident, candidate=request):
                grade = student([dict(role="user", content=prompt)], max_output_tokens=256)
        except ValueError as error:
            if "Incomplete student response" not in str(error):
                raise
            return dict(request=request, status="incomplete", score=None)
        verdict = grade.strip().casefold()
        return dict(
            request=request,
            status="scored" if verdict in {"yes", "no"} else "unjudged",
            score=int(verdict == "yes") if verdict in {"yes", "no"} else None,
            answer_sha=sha(answer),
        )

    todo = sorted(jobs.keys() - known)
    random.Random(8127).shuffle(todo)
    pending = iter(todo)
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(evaluate, request) for request in islice(pending, 10)}
        errors = []
        while futures:
            done, futures = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    row = future.result()
                except Exception as error:
                    errors.append(error)
                    continue
                append(target, row)
                known.add(row["request"])
                if len(known) % 50 == 0:
                    print(f"Scored {len(known)}/{len(jobs)} paired requests", flush=True)
            if not errors:
                futures.update(
                    pool.submit(evaluate, request) for request in islice(pending, len(done))
                )
        if errors:
            raise errors[0]


def summarize(plan):
    grades = {r["request"]: r for r in rows(OUT / "grades.jsonl")}
    fees = _meter_rows(campaign.DEFAULT_LEDGER, (RUN,)) if grades else []
    by_request = {
        hashlib.sha256(entry["request"].encode()).hexdigest(): entry["arm"]
        for entry in plan["entries"]
    }
    by_arm = {}
    paired_scores = {}
    for arm in ARMS:
        data = [r | grades.get(r["request"], {}) for r in plan["entries"] if r["arm"] == arm]
        arm_fee = [f for f in fees if by_request[f["candidate_hash"]] == arm]
        reader = [f for f in arm_fee if f["stage"] == "scale-native.answer"]
        paired_scores[arm] = {r["id"]: r["score"] for r in data if r.get("score") is not None}
        by_arm[arm] = dict(
            complete=sum(r.get("score") is not None for r in data),
            old_correct=sum(r["old_score"] for r in data),
            correct=sum(r.get("score") == 1 for r in data),
            truncated=sum(r["truncated"] for r in data),
            changed=Counter(
                f"{r['old_score']}->{r['score']}" for r in data if r.get("score") is not None
            ),
            by_category={
                category: {
                    "n": sum(r["category"] == category for r in data),
                    "correct": sum(r["category"] == category and r.get("score") == 1 for r in data),
                }
                for category in sorted({r["category"] for r in data})
            },
            changed_with_truncated_packet=sum(
                r["truncated"] and r.get("score") is not None and r["score"] != r["old_score"]
                for r in data
            ),
            reader_input_tokens=sum(f["prompt"] or 0 for f in reader),
            reader_output_tokens=sum(f["completion"] or 0 for f in reader),
            reader_p95_ms=p95([f["elapsed_ms"] for f in reader if f["elapsed_ms"] is not None]),
            retrieval_p95_ms=None,
            cost_by_stage_microusd={
                stage: sum(
                    fee["actual"] or 0 for fee in arm_fee if fee["stage"] == f"scale-native.{stage}"
                )
                for stage in ("answer", "grade")
            },
        )
    pairs = {}
    for first, second in combinations(ARMS, 2):
        left, right = paired_scores[first], paired_scores[second]
        pairs[f"{first}/{second}"] = Counter(
            f"{left[ident]}/{right[ident]}" for ident in left.keys() & right.keys()
        )
    usage = dict(
        costs_microusd=sum(r["actual"] or 0 for r in fees),
        pending_microusd=sum(r["held"] for r in fees if r["actual"] is None),
        prompt_tokens=sum(r["prompt"] or 0 for r in fees),
        completion_tokens=sum(r["completion"] or 0 for r in fees),
        receipts=sum(r["actual"] is not None for r in fees),
    )
    report = dict(arms=by_arm, paired_scores=pairs, usage=usage, question_count=plan["n"])
    campaign.write_json(OUT / "result.json", report)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    plan, jobs = freeze()
    if args.live:
        acquire(plan, jobs)
    summarize(plan)


if __name__ == "__main__":
    main()
