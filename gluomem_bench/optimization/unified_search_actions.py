"""Acquire matched, metered structured-action outcomes for the five-family replay search."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from dotenv import dotenv_values

from . import campaign, metering
from .chrono_actions import messages
from .chrono_reader import open_ledger
from .decision_reader import grade_answer
from .field_trial import action_request
from .multitask_data import ContextUnit, MemorySample
from .scaled_rank import BYTE_BUDGET, RankCache

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "autoresearch/scaled-search-261203/live"
OUTPUT = ROOT / "autoresearch/unified-261203/search"
BASE = "word_seed"
CONFIGS = {
    BASE: ("base", "seed"),
    "char_seed": ("gepa", "seed"),
    "char_check": ("gepa", "check"),
    "char_resolve": ("gepa", "resolve"),
}
EVERYDAY = "everyday"
_REQUESTED_HISTORY = re.compile(
    r"\boriginal\b|\bprevious\b|\bbefore\b[^?.]*\bchang\w*\b", re.IGNORECASE
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chronology(source):
    """Apply writes and corrections as of each request, removing all revisions on withdrawal."""
    for history in read(source)["histories"]:
        units = {}
        current = previous = ()
        last = None
        for sequence, event in enumerate(history["steps"]):
            stamp = datetime.fromisoformat(event["time"])
            if last is not None and stamp < last:
                raise ValueError("Out-of-order action history")
            last = stamp
            operation = event["op"]
            if operation == "ask":
                question = event["query"]
                if "fields" in event:
                    question = action_request(event)
                if event.get("kind") == "ordinary":
                    question += ' Put the shortest supported answer in the "answer" field.'
                # The caller supplies the historical visibility flag upstream. A matching
                # explicit request for the original state uses the same lawful view.
                historical = event.get("historical", False) or bool(
                    _REQUESTED_HISTORY.search(question)
                )
                case = MemorySample(
                    EVERYDAY,
                    event["task"],
                    event["id"],
                    history["id"],
                    "train",
                    question,
                    previous if historical else current,
                )
                yield case
                continue
            name = event["source"]
            if operation == "withdraw":
                units.pop(name)
            elif operation in {"write", "correct"}:
                revisions = units.setdefault(name, [])
                revisions.append(ContextUnit(str(sequence), event["text"], stamp, name))
            else:
                raise ValueError("Unexpected lifecycle operation")
            current = tuple(sorted((r[-1] for r in units.values()), key=lambda row: row.timestamp))
            previous = tuple(
                sorted((u for r in units.values() for u in r), key=lambda u: u.timestamp)
            )


class BoundedStudentLedger:
    def __init__(self, ledger):
        self._ledger = ledger
        self.run = ledger.run

    def reserve(self, role, model, digest, _hold):
        return self._ledger.reserve(role, model, digest, campaign.STUDENT_RATES.charge(16384, 768))

    def connect(self):
        return self._ledger.connect()

    def settle(self, *args, **kwargs):
        return self._ledger.settle(*args, **kwargs)


def acquire(phase, source, gold, out, arms=tuple(CONFIGS), *, routed=None, archive=ARCHIVE):
    destination = out / f"everyday-{phase}.jsonl"
    manifest_path = archive / "outcomes-manifest.json"
    manifest = read(manifest_path)
    if manifest["model"] != campaign.STUDENT or manifest["packet_bytes"] != BYTE_BUDGET:
        raise ValueError("The synthetic trial must match the public model and packet cap")
    cases = tuple(chronology(source))
    labels = read(gold)
    if {c.id for c in cases} != labels.keys() or len(cases) != len(labels):
        raise ValueError("Action labels and request roster differ")
    index = RankCache(cases)
    packets = {}
    ranks = {rank for rank, _ in CONFIGS.values()}
    for case in cases:
        packets[case.id] = {
            rank: index.packet(case, manifest["rank_policies"][rank]) for rank in ranks
        }
    planned = {
        case.id: tuple(sorted(set(routed(packets[case.id]["base"].bytes_used)))) if routed else arms
        for case in cases
    }
    signature = {
        "protocol": "action-exact-json-v2",
        "source": sha(source),
        "gold": sha(gold),
        "public_configuration": sha(manifest_path),
        "planned": planned,
    }
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    plan = out / f"everyday-{phase}-plan.json"
    run = f"dec03-unified-action-{phase}-{fingerprint[:12]}"
    if plan.exists():
        previous = read(plan)
        if previous.get("protocol"):
            if previous["fingerprint"] != fingerprint:
                raise ValueError("Action acquisition resume fingerprint changed")
        else:
            # The first recorded panels bound the exact script hash, including formatting.
            # Keep their original run and fingerprint, and only reuse completed panels.
            if (
                not destination.exists()
                or len(rows(destination)) != previous["planned_requests"]
                or previous["source_sha256"] != signature["source"]
                or previous["gold_sha256"] != signature["gold"]
            ):
                raise ValueError("Recorded action panel is incomplete or its input changed")
            return
    campaign.write_json(
        plan,
        {
            "protocol": signature["protocol"],
            "ledger_run": run,
            "source_sha256": signature["source"],
            "gold_sha256": signature["gold"],
            "fingerprint": fingerprint,
            "cases": len(cases),
            "arms": list(arms),
            "planned_requests": sum(map(len, planned.values())),
            "evidence_bytes": BYTE_BUDGET,
            "max_output_tokens": 768,
            "raw_source_replay": True,
        },
    )
    ledger = open_ledger(fingerprint, run=run, cap=700_000)
    credential = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(
        ROOT.parents[1] / ".env.local", interpolate=False
    ).get("OPENROUTER_API_KEY")
    student = metering.MeteredModel(
        role="student",
        key=credential,
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        client=metering.post_json,
        ledger=BoundedStudentLedger(ledger),
    )
    existing = (
        {(row["example"], row["arm"]) for row in rows(destination)}
        if destination.exists()
        else set()
    )
    pending = [
        (case, arm) for case in cases for arm in planned[case.id] if (case.id, arm) not in existing
    ]
    random.Random(10943).shuffle(pending)

    def work(job):
        case, arm = job
        rank, reader = CONFIGS[arm]
        packet = packets[case.id][rank].text
        if len(packet.encode("utf-8")) > BYTE_BUDGET:
            raise ValueError("Action packet exceeds the public packet cap")
        payload = messages(case.query, packet, manifest["reader_instructions"][reader])
        if len(json.dumps(payload, ensure_ascii=False).encode()) > 8192:
            raise ValueError("Action request exceeds public request cap")
        start = time.perf_counter()
        status = "scored"
        with metering.trace_scope(
            f"unified.answer.{arm}", case_id=f"{phase}/{EVERYDAY}/{case.id}", candidate=arm
        ):
            try:
                answer = student(payload, max_output_tokens=768)
            except (RuntimeError, ValueError, OSError) as error:
                status = type(error).__name__
                answer = ""
        grade = grade_answer(answer, labels[case.id])
        return {
            "dataset": EVERYDAY,
            "task": case.task,
            "group": case.group,
            "example": case.id,
            "arm": arm,
            "status": status,
            "value": float(grade.pop("success")),
            "ask_ms": round((time.perf_counter() - start) * 1000),
            "bytes": packets[case.id][rank].bytes_used,
            "baseline_bytes": packets[case.id]["base"].bytes_used,
            "packet_sha256": hashlib.sha256(packet.encode("utf-8")).hexdigest(),
            **grade,
        }

    with (
        destination.open("a", encoding="utf-8") as handle,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        for row in pool.map(work, pending):
            print(json.dumps(row, sort_keys=True), file=handle, flush=True)
    campaign.write_json(
        out / f"everyday-{phase}-usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, run)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("discovery", "validation", "confirmation"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    acquire(args.phase, args.source, args.gold, args.out, archive=args.archive)


if __name__ == "__main__":
    main()
