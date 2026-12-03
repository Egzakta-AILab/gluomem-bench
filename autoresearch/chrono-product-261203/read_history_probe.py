"""Evaluate a separately reported native Mem0 history lookup on the same audit actions."""

import json
from time import perf_counter

from dotenv import dotenv_values

from gluomem_bench.optimization import campaign, metering
from gluomem_bench.optimization.chrono_actions import grade, messages
from gluomem_bench.optimization.chrono_reader import OUT, SECRET_PATH, read_json, rows, sha


def main():
    out = OUT
    result = out / "competitors/history-probe-results.json"
    if result.exists():
        raise ValueError("History probe already evaluated")
    gold = read_json(out / "holdout-gold.json")
    corpus = read_json(out / "holdout.json")
    queries = {
        s["id"]: s["query"]
        for h in corpus["histories"]
        for s in h["steps"]
        if s["op"] == "ask" and s["task"] == "historical"
    }
    evidence = rows(out / "competitors/history-probe.jsonl")
    if {r["id"] for r in evidence} != queries.keys() or len(evidence) != len(queries):
        raise ValueError("Unexpected historical probe roster")
    run = "dec03-chrono-" + ("stress-" if out.name == "stress" else "") + "mem0-history-probe"
    ledger = metering.Ledger(campaign.DEFAULT_LEDGER, run, 450000, sha(evidence))
    model = metering.MeteredModel(
        role="student",
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"].strip(),
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=metering.post_json,
    )
    outcomes = []
    for packet in evidence:
        ident = packet["id"]
        start = perf_counter()
        with metering.trace_scope("history.action", case_id=ident):
            answer = model(messages(queries[ident], packet["text"]), max_output_tokens=128)
        outcomes.append(
            {
                "id": ident,
                "answer": answer,
                "reader_ms": 1000 * (perf_counter() - start),
                **grade(answer, gold[ident]),
            }
        )
    campaign.write_json(
        result,
        {
            "correct": sum(r["success"] for r in outcomes),
            "n": len(outcomes),
            "outcomes": outcomes,
            "usage": campaign.budget_report(campaign.DEFAULT_LEDGER, ledger.run)["run"],
        },
    )
    print(json.dumps({"correct": sum(r["success"] for r in outcomes), "n": len(outcomes)}))


if __name__ == "__main__":
    main()
