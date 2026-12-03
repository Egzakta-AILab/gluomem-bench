"""Reproduce the everyday scores and bill from saved artifacts, without API calls."""
import argparse
import collections
import json
import math
import sqlite3
import statistics
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[3] / "tmp/deepseek-suite-50"
SYSTEMS = ("gluomem", "lookup", "active", "mem0", "cognee")


def read_jsonl(path):
    if path.is_file():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return []


def latency(values):
    if not values:
        return None
    return {"median": statistics.median(values), "p95": sorted(values)[math.ceil(len(values) * 0.95) - 1]}


def collect(suite):
    corpus = json.loads((HERE / "corpus.json").read_bytes())
    with sqlite3.connect(suite / "openrouter.sqlite") as db:
        ledger = db.execute(
            "SELECT job,task,held,actual,prompt,completion FROM calls WHERE job LIKE 'everyday-comparison%'"
        ).fetchall()
    measurements = {}
    for system in SYSTEMS:
        rows, receipts = {}, {}
        write_s = 0
        provider_usd = collections.Counter()
        first_ids = {hist["tasks"][0]["id"] for hist in corpus["histories"]}
        for hist in corpus["histories"]:
            key = hist["id"]
            out = suite / "everyday-comparison" / system / key / "locomo"
            status = out / "result.json"
            receipts[key] = json.loads(status.read_bytes()) if status.exists() else {"status": "not-run"}
            calls = read_jsonl(out / "calls.jsonl")
            phases = {r["call"]: ("read" if r.get("task") in ("search", "reader", "planner") else "write")
                      for r in calls if r.get("status") == "started"}
            for record in calls:
                if record.get("status") == "returned":
                    provider_usd[phases[record["call"]]] += Decimal(str(record["usage"]["cost"]))
            elapsed = receipts[key].get("write_s")
            if elapsed is None:
                write_s = None
            elif write_s is not None:
                write_s += elapsed
            saved = read_jsonl(out / "qa.jsonl")
            observed = {r["id"]: r for r in saved}
            assert len(observed) == len(saved)
            assert set(observed) <= {task["id"] for task in hist["tasks"]}
            for task in hist["tasks"]:
                row = observed.get(task["id"], {"status": "missing"})
                success = row["status"] == "answered" and row["answer"].strip().upper() == task["gold"]
                rows[task["id"]] = {**row, "correct": success, "gold": task["gold"]}
        by_phase = {}
        for job, task, held, actual, prompt, completion in ledger:
            if job.replace("\\", "/").split("/")[1] != system:
                continue
            phase = "read" if task in ("search", "reader", "planner") else "write"
            target = by_phase.setdefault(phase, collections.Counter())
            target["attempts"] += 1
            if actual is None:
                target["unsettled_reservation_microusd"] += held
            else:
                target.update(receipts=1, ledger_microusd=actual,
                              prompt_tokens=prompt, completion_tokens=completion)
        for phase, total in provider_usd.items():
            by_phase.setdefault(phase, collections.Counter())["provider_usd"] = float(total)
        times = [r["qa_s"] for r in rows.values() if r["status"] == "answered"]
        warm = [r["qa_s"] for k, r in rows.items() if r["status"] == "answered" and k not in first_ids]
        search = [r["search_s"] for r in rows.values() if r["status"] == "answered"]
        plans = collections.Counter(r["plan_outcome"] for r in rows.values() if "plan_outcome" in r)
        source_lines = [sum(line.startswith("Source [") for line in r.get("evidence", "").splitlines())
                        for r in rows.values()]
        measurements[system] = dict(
            eligible=len(rows), correct=sum(r["correct"] for r in rows.values()),
            completion=collections.Counter(r["status"] for r in rows.values()),
            write_s=write_s, read_s=latency(times), warm_read_s=latency(warm),
            pre_reader_s=latency(search), by_phase=by_phase,
            receipts=receipts, plans=plans, packets_with_source=sum(n > 0 for n in source_lines),
            rendered_source_lines=sum(source_lines), tasks=rows,
        )
    return measurements


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(json.dumps(collect(args.suite), indent=2))
