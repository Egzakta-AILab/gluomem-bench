"""Compare an exact history-only character index on frozen validation questions."""

from __future__ import annotations

import argparse
import json
import math
import random
import tracemalloc
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns

from gluomem_bench.optimization.campaign import write_json
from gluomem_bench.optimization.multitask_live import digest
from gluomem_bench.optimization.scaled_panels import build_panels
from gluomem_bench.optimization.scaled_rank import (
    BASE,
    RankCache,
    _char_counts,
    _word_counts,
    packet,
)
from gluomem_bench.optimization.scaled_serving_index import CHAR_DENSITY, CharacterHistoryIndex

BENCH_ROOT = Path(__file__).resolve().parents[2]


def _clear():
    _char_counts.cache_clear()
    _word_counts.cache_clear()


def _ms(start):
    return (perf_counter_ns() - start) / 1e6


def _latency(values):
    return {
        "p50_ms": median(values),
        "p95_ms": sorted(values)[math.ceil(len(values) * 0.95) - 1],
        "mean_ms": fmean(values),
        "total_ms": sum(values),
    }


def _roster(cases):
    families = defaultdict(lambda: defaultdict(list))
    for case in cases:
        families[case.dataset][id(case.units)].append(case)
    selected = []
    for _, histories in sorted(families.items()):
        chosen = []
        for rows in histories.values():
            rows.sort(key=lambda row: digest("history-index-query-v1/" + row.id))
        for rows in sorted(
            histories.values(),
            key=lambda row: (
                -len(row),
                digest("history-index-v1/" + row[0].id),
            ),
        ):
            take = min(4, 8 - len(chosen))
            chosen.extend(rows[:take])
            if len(chosen) == 8:
                break
        if len(chosen) < 8:
            selected_ids = {row.id for row in chosen}
            remaining = sorted(
                (row for rows in histories.values() for row in rows if row.id not in selected_ids),
                key=lambda row: digest("history-index-query-v1/" + row.id),
            )
            chosen.extend(remaining[: 8 - len(chosen)])
        if len(chosen) != 8:
            raise ValueError("Expected eight validation queries per family")
        selected.extend(chosen)
    return selected


def _timed_packets(rows, policy, *, cold_per_query=False):
    _clear()
    output = []
    elapsed = []
    for row in rows:
        if cold_per_query:
            _clear()
        start = perf_counter_ns()
        output.append(packet(row, policy))
        elapsed.append(_ms(start))
    return output, elapsed


def _timed_history(rows):
    _clear()
    start = perf_counter_ns()
    index = CharacterHistoryIndex(rows[0].units)
    build_ms = _ms(start)
    output = []
    elapsed = []
    for row in rows:
        start = perf_counter_ns()
        output.append(index.packet(row.query))
        elapsed.append(_ms(start))
    return index, output, build_ms, elapsed


def _traced_bytes(rows):
    _clear()
    tracemalloc.start()
    try:
        index = CharacterHistoryIndex(rows[0].units)
        retained, peak = tracemalloc.get_traced_memory()
        return {
            "retained_bytes_including_shared_caches": retained,
            "build_peak_bytes_including_shared_caches": peak,
            "retained_posting_bytes": index.retained_posting_bytes(),
        }
    finally:
        tracemalloc.stop()
        _clear()


def run(data_dirs, out, repeat):
    _, _, validation, _, audit = build_panels(data_dirs, BENCH_ROOT)
    frozen = BENCH_ROOT / "autoresearch/scaled-search-261203/retrieval/summary.json"
    if json.loads(frozen.read_text(encoding="utf-8"))["nominees"]["gepa"] != CHAR_DENSITY:
        raise ValueError("Frozen character policy changed")
    roster = _roster(validation)
    histories = defaultdict(list)
    for row in roster:
        histories[id(row.units)].append(row)
    if len({row.query for row in roster}) != len(roster):
        raise ValueError("Expected all benchmark requests to have distinct text")
    precomputed = RankCache(roster)
    memory = {}
    receipts = []
    methods_order = ("cold_char", "cached_tokens_char", "cold_bm25", "index")
    for rows in histories.values():
        case_timing = defaultdict(list)
        builds = []
        expected = tuple(precomputed.packet(row, CHAR_DENSITY) for row in rows)
        for iteration in range(repeat):
            methods = list(methods_order)
            random.Random(f"{rows[0].id}/{iteration}").shuffle(methods)
            for method in methods:
                if method == "index":
                    index, actual, build_ms, elapsed = _timed_history(rows)
                    builds.append(build_ms)
                else:
                    actual, elapsed = _timed_packets(
                        rows,
                        BASE if method == "cold_bm25" else CHAR_DENSITY,
                        cold_per_query=method != "cached_tokens_char",
                    )
                if method != "cold_bm25" and tuple(actual) != expected:
                    raise AssertionError(f"Packet parity failed for {method}: {rows[0].id}")
                case_timing[method].append(elapsed)
            if index.packets(row.query for row in rows) != expected:
                raise AssertionError(f"Batch parity failed on history of {rows[0].id}")
        indexed = [median(values) for values in zip(*case_timing["index"], strict=True)]
        cached = [median(values) for values in zip(*case_timing["cached_tokens_char"], strict=True)]
        build = median(builds)
        break_even = None
        if len(rows) > 1:
            after_first_savings = fmean(cached[1:]) - fmean(indexed[1:])
            first_request_gap = build + indexed[0] - cached[0]
            if first_request_gap <= 0:
                break_even = 1
            elif after_first_savings > 0:
                break_even = 1 + math.ceil(first_request_gap / after_first_savings)
        receipt = {
            "dataset": rows[0].dataset,
            "query_ids": [row.id for row in rows],
            "history_turns": len(rows[0].units),
            "build_ms": build,
            "retained_posting_bytes": index.retained_posting_bytes(),
            "break_even_queries_vs_warm_token_baseline": break_even,
            "timings": {
                method: [median(values) for values in zip(*runs, strict=True)]
                for method, runs in case_timing.items()
            },
        }
        receipts.append(receipt)
        if rows[0].dataset not in memory:
            memory[rows[0].dataset] = _traced_bytes(rows)
    repeated = [row for row in receipts if len(row["query_ids"]) > 1]

    def summarize(samples):
        timing = {
            method: _latency([value for row in samples for value in row["timings"][method]])
            for method in methods_order
        }
        build = sum(row["build_ms"] for row in samples)
        query_total = timing["index"]["total_ms"]
        questions = sum(len(row["query_ids"]) for row in samples)
        return {
            "queries": questions,
            "histories": len(samples),
            "timings": timing,
            "build_ms": _latency([row["build_ms"] for row in samples]),
            "posting_bytes": {
                "median": median(row["retained_posting_bytes"] for row in samples),
                "max": max(row["retained_posting_bytes"] for row in samples),
            },
            "history_index_amortized_ms_per_query_at_observed_reuse": (build + query_total)
            / questions,
            "elapsed_build_plus_queries_ms": build + query_total,
        }

    write_json(
        out,
        {
            "policy": CHAR_DENSITY,
            "repetitions_per_history": repeat,
            "corpus_provenance": audit["dataset_hashes"],
            "all": summarize(receipts),
            "repeated_histories": summarize(repeated),
            "traced_build_memory_examples": memory,
            "packet_mismatches": 0,
            "histories": receipts,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    run(args.data_dir, args.out, args.repeat)
