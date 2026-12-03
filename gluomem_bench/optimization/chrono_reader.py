"""Run matched action readers on newly available native product packets."""

import argparse
import hashlib
import json
import os
import random
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from dotenv import dotenv_values

from . import campaign, metering
from .chrono_actions import grade, messages

OUT = Path(__file__).resolve().parents[2] / "autoresearch/chrono-product-261203"
RUN = "dec03-chrono-actions-v1"
CAP = 3_500_000
SECRET_PATH = OUT.parents[3] / ".env.local"
if os.environ.get("GLUOMEM_CHRONO_PANEL") == "stress":
    OUT = OUT / "stress"
    RUN = "dec03-chrono-stress-actions-v1"
    CAP = 1_400_000
ARMS = ("empty", "gluo_base", "gluo_char", "mem0", "cognee", "gepa", "ada", "random")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    if not path.is_file():
        return []
    raw = path.read_bytes()
    return [json.loads(line) for line in raw.split(b"\n")[:-1] if line.strip()]


def sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def open_ledger(fingerprint, run=RUN, cap=CAP):
    path = campaign.DEFAULT_LEDGER.resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        registered = db.execute(
            "SELECT cap,fingerprint FROM optimization_runs WHERE run=?", (run,)
        ).fetchone()
    if registered is None:
        return metering.Ledger(path, run, cap, fingerprint)
    if registered != (cap, fingerprint):
        raise ValueError("Reader run fingerprint or budget changed")
    ledger = metering.Ledger.__new__(metering.Ledger)
    ledger.run, ledger.cap, ledger.uri = run, cap, path.as_uri() + "?mode=rw"
    return ledger


def packets(questions):
    items = [
        {"arm": "empty", "id": ident, "text": "", "latency_ms": 0, "status": "ok"}
        for ident in questions
    ]
    for rel in (
        "gluo/packets-holdout.jsonl",
        "competitors/packets.jsonl",
        "search/packets-holdout.jsonl",
    ):
        for item in rows(OUT / rel):
            if rel.startswith("gluo/") and item["arm"] in {"gluo_word", "gluo_hybrid_char"}:
                continue
            items.append(item)
    indexed = {}
    for item in items:
        ident = item["arm"], item["id"]
        if item["id"] not in questions or item["arm"] not in ARMS:
            raise ValueError(f"Non-frozen action/arm in packet file: {ident}")
        if len(item["text"].encode("utf-8")) > 4096 or ident in indexed:
            raise ValueError(f"Duplicate or oversize packet: {ident}")
        indexed[ident] = item
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-minutes", type=int, default=0)
    args = parser.parse_args()
    run_readers(OUT, RUN, CAP, ARMS, packets, args.wait_minutes)


def run_readers(
    directory,
    run,
    cap,
    arms,
    packet_loader,
    wait_minutes,
    *,
    query_for=None,
    result_dir="reader",
    reusable_trials=None,
):
    """Evaluate matching requests with a shared model, budget and resumable receipt cache."""
    corpus = read_json(directory / "holdout.json")
    labels = read_json(directory / "holdout-gold.json")
    questions = {
        s["id"]: (query_for(s) if query_for else s["query"])
        for h in corpus["histories"]
        for s in h["steps"]
        if s["op"] == "ask"
    }
    if questions.keys() != labels.keys():
        raise ValueError("Action labels and questions disagree")
    out = directory / result_dir
    out.mkdir(exist_ok=True)
    cache_file, attempts = out / "trials.jsonl", out / "requests.jsonl"
    cache = {r["key"]: r for r in rows(cache_file)}
    if reusable_trials:
        paths = [reusable_trials] if isinstance(reusable_trials, Path) else reusable_trials
        for path in paths:
            for receipt in rows(path):
                if receipt["status"] == "ok":
                    cache.setdefault(receipt["key"], receipt)
    started = {r["key"] for r in rows(attempts)}
    if started - cache.keys():
        raise ValueError(
            "Unfinished recorded dispatch; reconcile the reader ledger before resuming"
        )
    fingerprint = sha([corpus, messages("contract", ""), sorted(arms), campaign.STUDENT])
    ledger = open_ledger(fingerprint, run, cap)
    model = metering.MeteredModel(
        role="student",
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"].strip(),
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        client=metering.post_json,
        ledger=ledger,
    )
    deadline = time.monotonic() + wait_minutes * 60

    def invoke(job):
        token, (ident, payload) = job
        try:
            with metering.trace_scope("chrono.action", case_id=ident, candidate=token):
                ans = model(payload, max_output_tokens=128)
            return {"key": token, "id": ident, "answer": ans, "status": "ok"}
        except (ValueError, RuntimeError, OSError) as error:
            return {"key": token, "id": ident, "answer": "", "status": "error", "error": str(error)}

    def append(path, obj):
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(obj, ensure_ascii=False) + "\n")

    while True:
        available = packet_loader(questions)
        jobs, states = {}, {}
        for ident, p in available.items():
            payload = messages(questions[p["id"]], p["text"], p.get("instructions"))
            token = sha([p["id"], payload])
            states[ident] = token
            if token not in cache and p["status"] == "ok":
                jobs[token] = p["id"], payload
        ordered = list(jobs.items())
        random.Random(41).shuffle(ordered)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i in range(0, len(ordered), 4):
                batch = ordered[i : i + 4]
                for token, (ident, _) in batch:
                    append(attempts, {"key": token, "id": ident})
                for answer in pool.map(invoke, batch):
                    append(cache_file, answer)
                    cache[answer["key"]] = answer
                if sum(r["status"] == "error" for r in cache.values()) >= 8:
                    raise RuntimeError("Repeated reader failures; inspect metered receipts")
        scored = []
        for (arm, ident), token in states.items():
            p = available[arm, ident]
            entry = cache.get(token, {}) if p["status"] == "ok" else {}
            label = labels[ident]
            scored.append(
                {
                    "arm": arm,
                    "id": ident,
                    "task": label["task"],
                    "history": label["history"],
                    "response_key": token if entry else None,
                    "packet_status": p["status"],
                    "answer_status": entry.get("status", "unserved"),
                    "packet_bytes": len(p["text"].encode()),
                    "lookup_ms": p["latency_ms"],
                    "forbidden_in_packet": any(
                        v.casefold() in p["text"].casefold() for v in label["forbidden"]
                    ),
                    **grade(entry.get("answer"), label),
                }
            )
        campaign.write_json(out / "scores.json", scored)
        if len(states) == len(questions) * len(arms) or time.monotonic() >= deadline:
            break
        time.sleep(3)
    campaign.write_json(out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, run))
    distinct = len(set(states.values()))
    print(f"{len(scored)} arm/question outcomes, {distinct} distinct reader inputs")


if __name__ == "__main__":
    main()
