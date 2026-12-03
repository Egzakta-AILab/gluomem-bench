"""Replay one larger cited context over frozen native chat recall snapshots."""

import hashlib
import json
import math
import os
import sqlite3
from contextlib import closing
from statistics import mean
from time import perf_counter

from dotenv import dotenv_values
from gluomem.client.models import RecallResponse
from gluomem.context.cited_evidence import render_cited_recall
from paired_economics import reader_digest, rows
from replay import HERE, matches, read_one
from replay import RUN as ORIGINAL_RUN

from gluomem_bench.optimization import campaign, metering

RUN = "dec03-field-chat-cited-4k"
BUDGET = 4096
OUT = HERE / "cited-4k"
BASE = HERE / "live"
ARM = "source_hybrid_cited"
FILES = (
    "panel.json",
    "gold.json",
    "live/source-hybrid-native.jsonl",
    "live/packets.jsonl",
    "live/trials.jsonl",
)


def receipt_rows(ledger_run):
    uri = campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return {
            (case, digest): (cost, prompt, output, call_ms, receipt)
            for case, digest, cost, prompt, output, call_ms, receipt in db.execute(
                """SELECT u.case_id,u.payload_hash,c.actual,c.prompt,c.completion,
                          u.elapsed_ms,u.receipt
                FROM optimization_usage u JOIN calls c ON c.id=u.id
                WHERE u.run=? AND u.stage='chat-reader'""",
                (ledger_run,),
            )
        }


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def main():
    frozen = json.loads((HERE / "freeze.json").read_bytes())
    hashes = {file: hashlib.sha256((HERE / file).read_bytes()).hexdigest() for file in FILES}
    assert all(hashes[file] == digest for file, digest in frozen["hashes"].items())
    panel = json.loads((HERE / "panel.json").read_bytes())
    gold = json.loads((HERE / "gold.json").read_bytes())
    queries = {s["id"]: s for h in panel["histories"] for s in h["steps"] if s["op"] == "ask"}
    original = {(r["id"], r["arm"]): r for r in rows(BASE / "trials.jsonl")}
    replayed = {
        (r["id"], r["text"]): original[r["id"], r["arm"]] for r in rows(BASE / "packets.jsonl")
    }
    snapshots = {r["id"]: r for r in rows(BASE / "source-hybrid-native.jsonl")}
    assert set(queries) == set(snapshots) == set(gold)
    earlier_receipts = receipt_rows(ORIGINAL_RUN)
    key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(
        campaign.HERE.parents[3] / ".env.local"
    ).get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY is required")
    OUT.mkdir(exist_ok=False)
    manifest = {
        "hashes": hashes,
        "budget": BUDGET,
        "comparison_budget": 1536,
        "include_stored": False,
        "no_ingest": True,
        "max_concurrency": 1,
        "cost_cap_usd": 0.40,
        "run": RUN,
    }
    campaign.write_json(OUT / "manifest.json", manifest)
    meter = None
    records = []
    for case, question in queries.items():
        snapshot = snapshots[case]
        response = RecallResponse.model_validate(snapshot["response"])
        started = perf_counter()
        rendered = render_cited_recall(response, max_bytes=BUDGET, include_stored=False)
        replay_ms = snapshot["latency_ms"] + (perf_counter() - started) * 1000
        short = render_cited_recall(response, max_bytes=1536, include_stored=False)
        available = render_cited_recall(response, include_stored=False)
        prior = replayed.get((case, rendered.rendered))
        if prior is None:
            if meter is None:
                fingerprint = hashlib.sha256(
                    json.dumps(manifest, sort_keys=True).encode()
                ).hexdigest()
                ledger = metering.Ledger(
                    campaign.DEFAULT_LEDGER, RUN, metering.micros(0.40), fingerprint
                )
                meter = metering.MeteredModel(
                    role="student",
                    key=key,
                    model=metering.STUDENT,
                    rates=campaign.STUDENT_RATES,
                    ledger=ledger,
                    client=metering.post_json,
                )
            result = read_one(meter, question, rendered.rendered)
        else:
            result = {
                field: prior.get(field)
                for field in ("answer", "error", "latency_ms", "output", "status")
            }
        records.append(
            {
                "id": case,
                "kind": gold[case]["kind"],
                "text": rendered.rendered,
                "available_rows": len(available.references),
                "retained_rows": len(rendered.references),
                "retained_rows_1536": len(short.references),
                "bytes": len(rendered.rendered.encode()),
                "p95_retrieval_sample_ms": replay_ms,
                "reused": prior is not None,
                "receipt_key": reader_digest(question, rendered.rendered),
                "correct": result["status"] == "ok" and matches(result["answer"], gold[case]),
                "previous_correct": original[case, ARM]["correct"],
                **result,
            }
        )
    new_receipts = receipt_rows(RUN) if meter is not None else {}
    with (OUT / "trials.jsonl").open("w", encoding="utf-8") as sink:
        for row in records:
            receipt = (earlier_receipts if row["reused"] else new_receipts).get(
                (row["id"], row["receipt_key"]),
                (None, None, None, None, None),
            )
            (
                row["provider_cost_microusd"],
                row["input_tokens"],
                row["output_tokens"],
                row["provider_ms"],
                row["provider_receipt"],
            ) = receipt
            print(json.dumps(row, ensure_ascii=False), file=sink)
    scores = {
        kind: {
            "correct": sum(r["correct"] for r in records if r["kind"] == kind),
            "total": sum(r["kind"] == kind for r in records),
        }
        for kind in ("action", "mention", "null")
    }
    summary = dict(
        scores=scores,
        all_correct=sum(r["correct"] for r in records),
        total=len(records),
        previous_correct=sum(r["previous_correct"] for r in records),
        gains=[r["id"] for r in records if r["correct"] and not r["previous_correct"]],
        losses=[r["id"] for r in records if not r["correct"] and r["previous_correct"]],
        rows_available=sum(r["available_rows"] for r in records),
        rows_retained=sum(r["retained_rows"] for r in records),
        rows_retained_1536=sum(r["retained_rows_1536"] for r in records),
        queries_with_all_rows=sum(r["retained_rows"] == r["available_rows"] for r in records),
        queries_with_more_rows=sum(r["retained_rows"] > r["retained_rows_1536"] for r in records),
        mean_packet_bytes=mean(r["bytes"] for r in records),
        max_packet_bytes=max(r["bytes"] for r in records),
        reused=sum(r["reused"] for r in records),
        new_calls=len(new_receipts),
        reader_p95_ms=p95([r["latency_ms"] for r in records]),
        new_reader_p95_ms=p95([r["latency_ms"] for r in records if not r["reused"]])
        if any(not r["reused"] for r in records)
        else None,
        replayed_retrieval_p95_ms=p95([r["p95_retrieval_sample_ms"] for r in records]),
        reader_input_tokens=sum(r["input_tokens"] or 0 for r in records),
        reader_output_tokens=sum(r["output_tokens"] or 0 for r in records),
        served_equivalent_usd=sum(r["provider_cost_microusd"] or 0 for r in records) / 1_000_000,
        new_spend_usd=sum(r["provider_cost_microusd"] or 0 for r in records if not r["reused"])
        / 1_000_000,
        errors=[r["id"] for r in records if r["status"] != "ok"],
    )
    campaign.write_json(OUT / "scores.json", summary)
    if meter is not None:
        campaign.write_json(
            OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
