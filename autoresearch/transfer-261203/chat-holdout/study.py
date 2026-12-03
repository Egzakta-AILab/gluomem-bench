"""Reproduce the frozen prospective synthetic conversation comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import socket
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from math import ceil
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2]))

from dotenv import dotenv_values
from gluomem_bench.optimization import campaign, conversation_transfer, metering, multitask_search
from gluomem_bench.optimization.chrono_gluo import GluoHistory, build_runtime, pack_evidence
from gluomem_bench.optimization.chrono_reader import SECRET_PATH, open_ledger, sha
from gluomem_bench.optimization.conversation_transfer import BUDGET, TurnIndex
from gluomem_bench.optimization.multitask_data import ContextUnit, MemorySample
from gluomem_bench.optimization.multitask_live import SEED, messages
from gluomem_bench.optimization.scaled_campaign_report import _meter_rows
from gluomem_bench.optimization.unified_public import documents
from gluomem_bench.optimization.unified_search_actions import BoundedStudentLedger

ARMS = ("native", "unexpanded", "expanded", "empty")
CAP = 750_000
OUT_MAX = 768
WORKERS = 8
FORMAT = 'Return only a JSON object with one key, "answer". Give the shortest supported answer as a string, or use null if the records do not establish an answer.'


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_corpus():
    manifest = read("manifest.json")
    for name, digest in manifest["sha256"].items():
        assert digest_file(OUT / name) == digest
    local = OUT.parent / "conversation/freeze.json"
    frozen = json.loads(local.read_text(encoding="utf-8"))
    assert digest_file(Path(conversation_transfer.__file__)) == frozen["source_sha256"]
    assert digest_file(Path(multitask_search.__file__)) == frozen["ranker_sha256"]
    assert frozen["byte_budget"] == BUDGET and frozen["arms"] == {"expanded": True, "unexpanded": False}
    return read("holdout.json"), local


def save(name, obj):
    campaign.write_json(OUT / name, obj)


def packetize():
    corpus, _ = frozen_corpus()
    assert not (OUT / "packets.json").exists()
    os.environ["HF_HUB_OFFLINE"] = "1"
    cfg, embedder, extractors = build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    if hasattr(embedder, "_load"):
        embedder._load()
    packets = {}
    builds = {}
    with TemporaryDirectory(dir=OUT) as scratch:
        for h in corpus["histories"]:
            turns = [
                ContextUnit(t["id"], f'{t["role"]}: {t["content"]}', datetime.fromisoformat(t["timestamp"]), str(j))
                for j, s in enumerate(h["sessions"]) for t in s
            ]
            source_dates = [t.timestamp for t in turns]
            assert source_dates == sorted(set(source_dates))
            pages, retained = documents(turns, 256*1024)
            assert retained == {t.id for t in turns} and sum(len(p.encode()) for p in pages) > BUDGET
            started = time.perf_counter_ns()
            index = TurnIndex("".join(pages))
            build_ms = (time.perf_counter_ns() - started) / 1e6
            assert len(index.units) == len(turns)
            with GluoHistory(Path(scratch) / (h["id"] + ".mind"), cfg, embedder, extractors, history_id=h["id"]) as memory:
                started = time.perf_counter_ns()
                for j, page in enumerate(pages, 1):
                    memory.apply({"time": source_dates[-1].isoformat(), "op": "write", "source": f"page-{j}", "text": page})
                builds[h["id"]] = {"page_writes": len(pages), "native_write_ms": (time.perf_counter_ns() - started) / 1e6, "turn_index_ms": build_ms}
                for q in h["questions"]:
                    assert source_dates[-1] < datetime.fromisoformat(q["at"])
                    ident, query = q["id"], q["query"]
                    started = time.perf_counter_ns()
                    evidence = pack_evidence(memory.retrieve({"time": q["at"], "query": query}))
                    packets[ident] = {"native": {"text": evidence, "ms": (time.perf_counter_ns() - started) / 1e6}}
                    for arm, expand in (("expanded", True), ("unexpanded", False)):
                        started = time.perf_counter_ns()
                        evidence = index.packet(query, expand=expand, max_bytes=BUDGET)
                        packets[ident][arm] = {"text": evidence, "ms": (time.perf_counter_ns() - started) / 1e6}
                    packets[ident]["empty"] = {"text": "", "ms": 0.0}
                    assert all(len(row["text"].encode()) <= BUDGET for row in packets[ident].values())
            print(f"Packetized {h['id']}", flush=True)
    assert len(packets) == 30
    save("packets.json", {"builds": builds, "questions": packets})


def plan():
    corpus, frozen = frozen_corpus()
    packets = read("packets.json")["questions"]
    jobs, assignment = {}, {}
    for h in corpus["histories"]:
        for q in h["questions"]:
            ident = q["id"]
            case = MemorySample("synthetic", "", ident, h["id"], "diagnostic", q["query"], (), instructions=FORMAT, question_date=q["at"][:10])
            assignment[ident] = {}
            for arm in ARMS:
                payload = messages(case, SEED.instructions, packets[ident][arm]["text"])
                assert len(json.dumps(payload, ensure_ascii=False).encode()) <= 8192
                name = ident + "/" + sha(payload)[:16]
                jobs.setdefault(name, payload)
                assignment[ident][arm] = name
    config = {
        "fixture_manifest_sha256": digest_file(OUT / "manifest.json"),
        "frozen_turn_ranker_sha256": digest_file(frozen),
        "implementation_sha256": digest_file(Path(__file__)),
        "packets_sha256": digest_file(OUT / "packets.json"),
        "native_config": "GluoHistory source-first, no extraction/cognify, incumbent hybrid, cached MiniLM",
        "model": metering.STUDENT,
        "provider_data_collection": "deny",
        "max_output_tokens": OUT_MAX,
        "cap_microusd": CAP,
        "workers": WORKERS,
        "assignment": assignment,
        "payload_hashes": {name: sha(payload) for name, payload in jobs.items()},
        "witness_coverage": "normalized full supporting-turn substrings",
        "judge": "arm-blind exact normalized string or null with fixed time aliases",
    }
    fingerprint = sha(config)
    config |= {"run": f"dec03-chat-holdout-{fingerprint[:12]}", "fingerprint": fingerprint}
    if (OUT / "plan.json").exists():
        assert config == read("plan.json"), "Frozen acquisition plan changed"
    else:
        save("plan.json", config)
    return config, jobs


def settled(run):
    return {
        row["case_id"]: row for row in _meter_rows(campaign.DEFAULT_LEDGER, (run,))
    }


def lines(path):
    if not path.exists():
        return []
    with path.open(encoding="utf8") as handle:
        return [json.loads(row) for row in handle if row.strip()]


def acquire(config, jobs):
    socket.getaddrinfo("openrouter.ai", 443)
    ledger = open_ledger(config["fingerprint"], run=config["run"], cap=CAP)
    credential = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(SECRET_PATH, interpolate=False).get("OPENROUTER_API_KEY")
    model = metering.MeteredModel(role="student", model=metering.STUDENT, key=credential, rates=campaign.STUDENT_RATES, ledger=BoundedStudentLedger(ledger), client=metering.post_json)
    output = OUT / "answers.jsonl"
    existing = {r["request"] for r in lines(output)}
    if settled(config["run"]).keys() - existing:
        raise RuntimeError("Ledger has a dispatch without a saved reader response")
    pending = sorted(jobs.keys() - existing)
    random.Random(54553).shuffle(pending)

    def answer(name):
        status = "scored"
        start = time.perf_counter_ns()
        with metering.trace_scope("chat.blinded.reader", case_id=name, candidate="seed"):
            try:
                content = model(jobs[name], max_output_tokens=OUT_MAX)
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                status, content = type(error).__name__, None
        return {"request": name, "status": status, "answer": content, "reader_ms": (time.perf_counter_ns() - start)/1e6}

    with output.open("a", encoding="utf8") as handle, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for start in range(0, len(pending), WORKERS):
            batch = list(pool.map(answer, pending[start:start+WORKERS]))
            for row in batch:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if len(batch) >= 3 and all(row["status"] != "scored" for row in batch):
                raise RuntimeError("Repeated reader failures")
            if start % 24 == 0 or start+WORKERS >= len(pending):
                print(f"Reader responses {len(existing)+start+len(batch)}/{len(jobs)}", flush=True)


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower(), re.ASCII))


def answer_text(text):
    normalized = normalize(text)
    normalized = re.sub(r"^(?:the |at |in |by |near |beside )+", "", normalized)
    if normalized in {"9 am", "9 a m", "9 00 am", "9 00 a m", "nine am", "nine a m", "nine in the morning"}:
        return "09 am"
    if normalized in {"11 am", "11 a m", "11 00 am", "11 00 a m", "eleven am", "eleven a m", "eleven in the morning"}:
        return "11 am"
    return normalized


def grade(raw, reference):
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1].removesuffix("```").strip()
    try:
        result = json.loads(text)
    except ValueError:
        return False
    if not isinstance(result, dict) or set(result) != {"answer"}:
        return False
    answer = result["answer"]
    return answer is None if reference is None else isinstance(answer, str) and answer_text(answer) == answer_text(reference)


def quantile_ms(values):
    ordered = sorted(values)
    return {"p50": median(ordered), "p95": ordered[ceil(0.95*len(ordered))-1]}


def report(config, jobs):
    corpus, _ = frozen_corpus()
    gold = read("holdout-gold.json")
    receipts = settled(config["run"])
    reader = {r["request"]: r for r in lines(OUT / "answers.jsonl")}
    assert reader.keys() == jobs.keys() == receipts.keys()
    assert all(r["served_model"] == metering.STUDENT and r["actual"] is not None for r in receipts.values())
    assert all(r["status"] == "scored" for r in reader.values())
    packets = read("packets.json")
    source = {t["id"]: normalize(t["content"]) for h in corpus["histories"] for s in h["sessions"] for t in s}
    cases = {}
    all_arms = {}
    for arm in ARMS:
        counts = Counter()
        coverage = Counter()
        task_scores = defaultdict(list)
        per_history = defaultdict(list)
        arms = []
        for ident, label in gold.items():
            name = config["assignment"][ident][arm]
            count = receipts[name]
            r = reader[name]
            packet = packets["questions"][ident][arm]
            witnesses = label["witness_ids"]
            findings = [w for w in witnesses if source[w] in normalize(packet["text"])]
            correct = grade(r["answer"], label["answer"])
            coverage.update({"witnesses_recalled": len(findings), "witnesses_total": len(witnesses), "full_cases": bool(witnesses) and findings == witnesses, "supported_cases": bool(witnesses)})
            counts.update({"actual_microusd": count["actual"], "input_tokens": count["prompt"], "output_tokens": count["completion"]})
            task_scores[label["task"]].append(correct)
            per_history[label["history"]].append(correct)
            args = {"correct": correct, "evidence_bytes": len(packet["text"].encode()), "reader_ms": r["reader_ms"], "retrieval_ms": packet["ms"], "matched_witnesses": findings}
            cases.setdefault(ident, {})[arm] = args
            arms.append(args)
        all_arms[arm] = {
            "exact": sum(a["correct"] for a in arms),
            "task_macro": fmean(fmean(s) for s in task_scores.values()),
            "task_exact": {task: [sum(s), len(s)] for task, s in task_scores.items()},
            "history_exact": {h: sum(s) for h, s in per_history.items()},
            "witness_coverage": dict(coverage),
            "reader": dict(counts),
            "median_evidence_bytes": median(a["evidence_bytes"] for a in arms),
            "request_retrieval_ms": quantile_ms([a["retrieval_ms"] for a in arms]),
            "reader_ms": quantile_ms([a["reader_ms"] for a in arms]),
        }
    paired = {}
    for a,b in (("unexpanded","native"),("expanded","native"),("unexpanded","expanded"),("unexpanded","empty")):
        paired[f"{a}_vs_{b}"] = dict(Counter(
            "gain" if s[a]["correct"] > s[b]["correct"] else "loss" if s[a]["correct"] < s[b]["correct"] else "tie"
            for s in cases.values()
        ))
    report_data = {
        "calls": len(reader),
        "actual_microusd": sum(c["actual"] for c in receipts.values()),
        "unsettled_holds_microusd": 0,
        "input_tokens": sum(c["prompt"] for c in receipts.values()),
        "output_tokens": sum(c["completion"] for c in receipts.values()),
        "arms": all_arms,
        "paired": paired,
        "builds": packets["builds"],
        "cases": cases,
    }
    save("results.json", report_data)
    print(json.dumps({key: value for key,value in report_data.items() if key not in {"cases","builds"}}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("packetize", "plan", "collect", "report"))
    args = parser.parse_args()
    if args.phase == "packetize":
        packetize()
        return
    config, jobs = plan()
    if args.phase == "collect":
        acquire(config, jobs)
    elif args.phase == "report":
        report(config, jobs)
    else:
        print(f"Frozen {len(jobs)} distinct reader requests under {config['run']}")


if __name__ == "__main__":
    main()
