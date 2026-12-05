"""Compact question-level receipts, with an exact dense retrieval diagnostic."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from v7_belebele import LANGS, digest, load


def rows(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def key(r):
    return tuple(r[k] for k in ("source", "query", "article", "q"))


def dense_ranks(data, cache):
    """Rank every passage by dot product of cached normalized TopK mean vectors."""
    ranks = {}
    for source in LANGS[:2]:
        passages = {k[0]: r["flores_passage"].strip() for k, r in data[source].items()}
        articles = list(sorted(passages))
        pos = {a: i for i, a in enumerate(articles)}
        docs = np.stack([cache["doc" + digest(passages[a])] for a in articles])
        for lang in LANGS if source == LANGS[0] else LANGS[:2]:
            items = list(data[lang].items())
            queries = np.stack([cache["query" + digest(r["question"])] for _, r in items])
            scores = queries @ docs.T
            for ((article, q), _), score in zip(items, scores, strict=True):
                ranks[(source, lang, digest(article), q)] = int(
                    np.where(np.argsort(-score, kind="stable") == pos[article])[0][0] + 1
                )
    return ranks


def cluster_interval(sample, first, second):
    grouped = defaultdict(list)
    for r in sample:
        grouped[r["article"]].append(int(r[first]) - int(r[second]))
    totals = np.array([(sum(v), len(v)) for v in grouped.values()])
    rng = np.random.default_rng(1403)
    boot = totals[rng.integers(len(totals), size=(3000, len(totals)))].sum(axis=1)
    return (100 * np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975])).round(2).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache", "first", "final", "reader", "handoffs", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--cpu", type=Path)
    p.add_argument("--gpu", type=Path)
    p.add_argument("--gpu-sdk", type=Path)
    p.add_argument("--wire", type=Path)
    a = p.parse_args()
    with np.load(a.cache) as archive:
        dense = dense_ranks(load(a.data), {k: archive[k] for k in archive.files})
    first = {key(r): r["hit"] for r in rows(a.first)}
    evidence = []
    for r in rows(a.final):
        k = key(r)
        ranks = r["frame_ranking"]
        evidence.append(
            dict(
                source=k[0],
                query=k[1],
                article=k[2],
                q=k[3],
                first=first[k],
                final=r["hit"],
                frame=k[2] in r["baseline_ids"],
                frame_rank=ranks.index(k[2]) + 1 if k[2] in ranks else None,
                dense_rank=dense[k],
                ms=r["ms"],
                bytes=r["bytes"],
            )
        )
    if len(evidence) != 5400 or len({key(r) for r in evidence}) != 5400:
        raise ValueError("Expected 5400 distinct directional questions")
    reader = list(rows(a.reader))
    handoffs = list(rows(a.handoffs))
    expected_reader = len({r["article"] for r in reader}) * 6 * 4
    if (
        not reader
        or len(reader) != expected_reader
        or len({(*key(r), r["arm"]) for r in reader}) != expected_reader
        or len(handoffs) != 192
    ):
        raise ValueError("Incomplete reader or lifecycle panel")
    timings = {}
    for name, path in (("live_cpu_sdk", a.cpu), ("live_gpu_sdk", a.gpu_sdk)):
        if path:
            timings[name] = [
                {k: r[k] for k in ("source", "query", "article", "q", "ms", "hit")}
                for r in rows(path)
            ]
    if a.gpu:
        timings["live_gpu_encoder"] = list(rows(a.gpu))
    if a.wire:
        timings["tool_response"] = [
            {
                k: r[k]
                for k in (
                    "source",
                    "query",
                    "article",
                    "q",
                    "ms",
                    "packet_tokens",
                    "wire_tokens",
                    "compact_tokens",
                )
            }
            for r in rows(a.wire)
        ]
    with gzip.open(a.output.with_suffix(".jsonl.gz"), "wt", encoding="utf-8") as out:
        for name, records in (
            ("retrieval", evidence),
            ("reader", reader),
            ("lifecycle", handoffs),
            *timings.items(),
        ):
            for r in records:
                out.write(json.dumps(dict(panel=name, **r), separators=(",", ":")) + "\n")
    result = {}
    labels = [(s, q) for s in LANGS[:2] for q in (LANGS if s == LANGS[0] else LANGS[:2])]
    for s, q in [*labels, ("all", "all")]:
        subset = [r for r in evidence if s == "all" or (r["source"], r["query"]) == (s, q)]
        subset_reader = [r for r in reader if s == "all" or (r["source"], r["query"]) == (s, q)]
        stats = {k: sum(r[k] for r in subset) for k in ("first", "frame", "final")}
        for rank in (1, 5, 32):
            stats[f"frame_top{rank}"] = sum((r["frame_rank"] or 10000) <= rank for r in subset)
            stats[f"dense_top{rank}"] = sum(r["dense_rank"] <= rank for r in subset)
        stats["n"] = len(subset)
        stats["paired_95pp_v_first"] = cluster_interval(subset, "final", "first")
        stats["paired_95pp_v_frame"] = cluster_interval(subset, "final", "frame")
        stats["p50_p95_ms"] = np.percentile([r["ms"] for r in subset], [50, 95]).round(2).tolist()
        stats["mean_bytes"] = round(np.mean([r["bytes"] for r in subset]), 1)
        stats["reader"] = {}
        pairs = {}
        for arm in ("empty", "frame", "v7", "oracle"):
            panel = [r for r in subset_reader if r["arm"] == arm]
            stats["reader"][arm] = dict(
                correct=sum(r["correct"] for r in panel),
                n=len(panel),
                input_tokens=round(np.mean([r["input_tokens"] for r in panel]), 1),
            )
            for r in panel:
                pairs.setdefault(key(r), {"article": r["article"]})[arm] = r["correct"]
        stats["reader_95pp_v_empty"] = cluster_interval(pairs.values(), "v7", "empty")
        stats["reader_95pp_v_frame"] = cluster_interval(pairs.values(), "v7", "frame")
        result[s + "/" + q] = stats
    for name, records in timings.items():
        result[name] = {
            "n": len(records),
            "p50_p95_ms": np.percentile([r["ms"] for r in records], [50, 95]).round(2).tolist(),
        }
        if name == "live_gpu_encoder":
            result[name]["min_cosine_to_frozen"] = min(r["cosine"] for r in records)
        if name == "tool_response":
            for field in ("wire_tokens", "packet_tokens", "compact_tokens"):
                result[name][field] = round(np.mean([r[field] for r in records]), 1)
    a.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
