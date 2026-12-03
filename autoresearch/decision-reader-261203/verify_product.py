"""Check the action helper against metered requests and reconstruct schema-aware routing."""

import hashlib
import json
from pathlib import Path
from statistics import mean

from gluomem.context.action_reader import build_action_messages

from gluomem_bench.optimization.chrono_reader import read_json, rows, sha
from gluomem_bench.optimization.chrono_report import percentile
from gluomem_bench.optimization.decision_reader import question_index

HERE = Path(__file__).resolve().parent


def summarize(selected):
    return {
        "requests": len(selected),
        "exact": sum(row["success"] for row in selected),
        "actions": sum(row["success"] for row in selected if row["kind"] == "action"),
        "forbidden": sum(row["stale_or_withdrawn_output"] for row in selected),
        "unsupported_fills": sum(row["unsafe_fills"] for row in selected),
        "false_abstentions": sum(row["false_abstentions"] for row in selected),
        "tokens": sum(row["prompt_tokens"] + row["completion_tokens"] for row in selected),
        "usd": sum(row["microdollars"] for row in selected) / 1e6,
        "lookup_and_reader_p95_ms": percentile(
            [row["reader_ms"] + row["lookup_ms"] for row in selected], 0.95
        ),
    }


def verify(split, folder):
    queries = question_index(read_json(folder / "holdout.json"))
    packets = {r["id"]: r["text"] for r in rows(folder / "source-first/packets.jsonl")}
    scores = {(r["arm"], r["id"]): r for r in read_json(HERE / f"{split}-scores.json")}
    baseline, routed, checks = [], [], 0
    for ident, query in queries.items():
        ordinary = query.get("kind") == "ordinary"
        previous = scores["incumbent", ident]
        row = previous if ordinary else scores["ada", ident]
        if not ordinary:
            packet = packets[ident]
            messages = build_action_messages(
                query["query"], argument_names=query["fields"], evidence=packet
            )
            if row["response_key"] != sha([ident, messages]):
                raise ValueError(f"Product action prompt differs from metered request on {ident}")
            if hashlib.sha256(packet.encode()).hexdigest() != row["evidence_sha256"]:
                raise ValueError(f"Product evidence differs on {ident}")
            checks += 1
        baseline.append(previous)
        routed.append(row)
    return {
        "product_action_payloads_verified": checks,
        "baseline": summarize(baseline),
        "routed": summarize(routed),
        "mean_incremental_reader_tokens": mean(
            (r["prompt_tokens"] + r["completion_tokens"])
            - (b["prompt_tokens"] + b["completion_tokens"])
            for r, b in zip(routed, baseline, strict=True)
        ),
    }


if __name__ == "__main__":
    result = {
        "policy": "Known tools use the action helper. Ordinary requests reuse the incumbent.",
        "selection": "Post hoc application policy reconstructed from frozen paid responses.",
        "regression": verify("regression", HERE.parent / "field-product-261203"),
        "fresh": verify("fresh", HERE / "holdout-fresh"),
    }
    (HERE / "product-verification.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
