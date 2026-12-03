"""Measure a single previously unseen query against the cached experimental serving path."""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

from gluomem_bench.optimization.campaign import write_json
from gluomem_bench.optimization.multitask_live import digest
from gluomem_bench.optimization.scaled_panels import build_panels
from gluomem_bench.optimization.scaled_rank import RankCache, _char_counts, _word_counts, packet


def summary(values):
    return {
        "p50_ms": round(median(values), 3),
        "p95_ms": round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    args = parser.parse_args()
    out = Path(__file__).resolve().parent
    _, _, validation, _, _ = build_panels(args.data_dir, out.parents[1])
    policies = json.loads((out / "retrieval/summary.json").read_text())["nominees"]
    by_family = defaultdict(list)
    for case in validation:
        by_family[case.dataset].append(case)
    cases = []
    for _, rows in sorted(by_family.items()):
        ordered = sorted(rows, key=lambda c: digest("serving-latency-1/" + c.id))
        seen = set()
        unique = []
        for c in ordered:
            if c.group not in seen:
                unique.append(c)
                seen.add(c.group)
        chosen = unique[:8]
        chosen_ids = {c.id for c in chosen}
        chosen.extend([c for c in ordered if c.id not in chosen_ids][: 8 - len(chosen)])
        cases.extend(chosen)
    start = perf_counter()
    shared = RankCache(cases)
    shared_ms = 1000 * (perf_counter() - start)
    jobs = [(c, name) for c in cases for name in policies]
    random.Random(42).shuffle(jobs)
    results = defaultdict(list)
    for c, name in jobs:
        policy = policies[name]
        _char_counts.cache_clear()
        _word_counts.cache_clear()
        start = perf_counter()
        single = packet(c, policy)
        cold = 1000 * (perf_counter() - start)
        start = perf_counter()
        cached = shared.packet(c, policy)
        warm = 1000 * (perf_counter() - start)
        results[name].append(
            {
                "dataset": c.dataset,
                "example": c.id,
                "turns": len(c.units),
                "cold_ms": cold,
                "precomputed_ms": warm,
                "same_packet": (single.text, single.ids) == (cached.text, cached.ids),
            }
        )
    write_json(
        out / "retrieval-latency.json",
        {
            "scope": "Single-request CPU retrieval including index construction versus packet "
            "selection with history and ranks precomputed for the exact query. "
            "No inference or network.",
            "cases": len(cases),
            "group_count": len({(c.dataset, c.group) for c in cases}),
            "precompute_all_queries_ms": shared_ms,
            "results": {
                name: {
                    "cold": summary([r["cold_ms"] for r in rows]),
                    "precomputed": summary([r["precomputed_ms"] for r in rows]),
                    "equal_packets": sum(r["same_packet"] for r in rows),
                    "cases": rows,
                }
                for name, rows in results.items()
            },
        },
    )


if __name__ == "__main__":
    main()
