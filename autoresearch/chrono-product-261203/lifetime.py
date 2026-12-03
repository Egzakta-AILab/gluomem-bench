"""Combine accepted native mutation receipts and question-level reader attribution."""

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

from gluomem_bench.optimization import campaign
from gluomem_bench.optimization.chrono_reader import read_json


def main(directory):
    results = read_json(directory / "results.json")
    gluo = read_json(directory / "gluo/metrics-holdout.json")
    competitors = read_json(directory / "competitors/cost-by-product.json")["products"]
    search = read_json(Path(__file__).resolve().parent / "search/freeze.json")["arms"]
    if any(candidate["write"] != "incumbent" for candidate in search.values()):
        raise ValueError("Learned writer requires its own product receipts")
    totals = {}
    for arm, result in results["arms"].items():
        if arm == "empty":
            write_cost, write_in, write_out = 0, 0, 0
        elif arm in competitors:
            product = competitors[arm]
            w = product["accepted_write"] if "accepted_write" in product else product["write"]
            write_cost, write_in, write_out = (
                w["actual_usd"],
                w["prompt_tokens"],
                w["completion_tokens"],
            )
        else:
            w = gluo["write_provider"] if "write_provider" in gluo else gluo["provider"]
            write_cost, write_in, write_out = (
                w["accounted_usd"],
                w["input_tokens"],
                w["output_tokens"],
            )
        reader = result["reader_attributed"]
        totals[arm] = {
            "actions_correct": result["correct"],
            "write_usd": write_cost,
            "read_usd": reader["settled_usd"],
            "lifetime_usd": write_cost + reader["settled_usd"],
            "input_tokens": write_in + reader["input_tokens"],
            "output_tokens": write_out + reader["output_tokens"],
            "per_success_usd": (write_cost + reader["settled_usd"]) / result["correct"]
            if result["correct"]
            else None,
            "p95_ms": result["lookup_plus_reader_ms"]["p95"],
        }
    probe = directory / "competitors/history-probe-results.json"
    if probe.exists():
        observed = read_json(probe)
        baseline = totals["mem0"]
        roster = [
            r
            for r in read_json(directory / "reader/scores.json")
            if r["arm"] == "mem0" and r["task"] == "historical"
        ]
        with closing(
            sqlite3.connect(campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            receipts = [
                db.execute(
                    """SELECT actual,prompt,completion FROM calls JOIN optimization_usage USING(id)
                   WHERE run=? AND candidate_hash=?""",
                    (
                        "dec03-chrono-stress-actions-v1"
                        if directory.name == "stress"
                        else "dec03-chrono-actions-v1",
                        hashlib.sha256(r["response_key"].encode()).hexdigest(),
                    ),
                ).fetchone()
                for r in roster
            ]
        saved_cost = sum(r[0] for r in receipts) / 1e6
        replacement = observed["usage"]["student"]
        succeeded = (
            baseline["actions_correct"] - sum(r["success"] for r in roster) + observed["correct"]
        )
        lifetime = baseline["lifetime_usd"] - saved_cost + replacement["accounted_usd"]
        totals["mem0_history_diagnostic"] = {
            **baseline,
            "actions_correct": succeeded,
            "read_usd": lifetime - baseline["write_usd"],
            "lifetime_usd": lifetime,
            "input_tokens": baseline["input_tokens"]
            - sum(r[1] for r in receipts)
            + replacement["input_tokens"],
            "output_tokens": baseline["output_tokens"]
            - sum(r[2] for r in receipts)
            + replacement["output_tokens"],
            "per_success_usd": lifetime / succeeded,
            "p95_ms": None,
        }
    campaign.write_json(
        directory / "lifetime.json",
        {
            "scope": "Costs for one accepted acquisition of each history and its reader requests. "
            "Repeated comparator acquisition attempts and research search costs are in the "
            "iteration ledger. Local compute and storage charges excluded. The historical "
            "diagnostic replaces only the matching historical Mem0 responses.",
            "arms": totals,
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
