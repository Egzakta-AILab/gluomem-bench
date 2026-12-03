"""Summarize paired chat outcomes and join their exact requests to the ledger."""

import hashlib
import json
import sqlite3
from contextlib import closing
from statistics import median

from replay import ARMS, HERE, RUN, STYLE

from gluomem_bench.optimization import campaign, metering


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def reader_digest(question, evidence):
    request = question["query"]
    if question["fields"]:
        request += "\nAction fields: " + ", ".join(question["fields"])
    body = {
        "model": metering.STUDENT,
        "messages": [
            {"role": "system", "content": STYLE},
            {"role": "user", "content": f"Archived conversation\n{evidence}\n\nRequest\n{request}"},
        ],
        "max_tokens": 256,
        "temperature": 0,
        "reasoning": {"enabled": False},
        "provider": {
            "data_collection": "deny",
            "max_price": {
                "prompt": float(campaign.STUDENT_RATES.input),
                "completion": float(campaign.STUDENT_RATES.output),
                "request": 0,
            },
        },
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def main():
    directory = HERE / "live"
    panel = json.loads((HERE / "panel.json").read_bytes())
    gold = json.loads((HERE / "gold.json").read_bytes())
    queries = {s["id"]: s for h in panel["histories"] for s in h["steps"] if s["op"] == "ask"}
    packets = {(row["id"], row["arm"]): row for row in rows(directory / "packets.jsonl")}
    grades = {(row["id"], row["arm"]): row for row in rows(directory / "trials.jsonl")}
    assert set(packets) == set(grades) == {(q, a) for q in queries for a in ARMS}
    with closing(
        sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        receipts = db.execute(
            """SELECT u.stage,u.case_id,u.payload_hash,c.actual,c.prompt,c.completion
            FROM optimization_usage u JOIN calls c ON c.id=u.id WHERE u.run=?""",
            (RUN,),
        ).fetchall()
    costs = {
        (case, payload): (actual, prompt, completion)
        for stage, case, payload, actual, prompt, completion in receipts
        if stage == "chat-reader"
    }
    writes = rows(directory / "writes.jsonl")
    assert len(writes) == 40
    detail = {}
    for arm in ARMS:
        paired = [(grades[q, arm]["correct"], grades[q, "incumbent"]["correct"]) for q in queries]
        action_paired = [
            (grades[q, arm]["correct"], grades[q, "incumbent"]["correct"])
            for q in queries
            if gold[q]["kind"] == "action"
        ]
        billing = [
            costs[q, reader_digest(question, packets[q, arm]["text"])]
            for q, question in queries.items()
        ]
        write_arm = "incumbent" if arm == "incumbent" else "source_first"
        write_rows = [r for r in writes if r["arm"] == write_arm]
        write_cost = sum((r[3] or 0) for r in receipts if r[0] == "chat-write-" + write_arm)
        detail[arm] = {
            "served_equivalent_reader_usd": sum((t[0] or 0) for t in billing) / 1_000_000,
            "reader_prompt_tokens": sum((t[1] or 0) for t in billing),
            "reader_completion_tokens": sum((t[2] or 0) for t in billing),
            "write_usd": write_cost / 1_000_000,
            "write_median_ms": median(r["latency_ms"] for r in write_rows),
            "paired_vs_incumbent": {
                "gains": paired.count((True, False)),
                "losses": paired.count((False, True)),
                "action_gains": action_paired.count((True, False)),
                "action_losses": action_paired.count((False, True)),
            },
            "by_history": {
                h["id"]: sum(
                    grades[q, arm]["correct"] for q in queries if gold[q]["history"] == h["id"]
                )
                for h in panel["histories"]
            },
        }
    campaign.write_json(directory / "paired-economics.json", detail)


if __name__ == "__main__":
    main()
