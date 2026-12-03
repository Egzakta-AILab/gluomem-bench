"""Compare cached MiniLM and lexical retrieval on a frozen training subset."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from statistics import fmean
from time import perf_counter

from gluomem_bench.optimization.multitask_data import load_multitask_data
from gluomem_bench.optimization.multitask_live import key
from gluomem_bench.optimization.multitask_objective import TaskKey
from gluomem_bench.optimization.scaled_dense import (
    CHANNEL_DEPTH,
    MAX_TOKENS,
    MiniLMReranker,
)
from gluomem_bench.optimization.scaled_panels import _select
from gluomem_bench.optimization.scaled_rank import BASE, RankCache, _pack, _Ranking

FAMILY_SIZE = 40


class MeteredMiniLM(MiniLMReranker):
    def _encode(self, texts):
        started = perf_counter()
        self.texts = len(texts)
        print(f"Encoding {self.texts} unique full-text hashes", flush=True)
        embeddings = super()._encode(texts)
        self.encoder_seconds = perf_counter() - started
        return embeddings


def metrics(support, rank, packet, byte_count):
    packed = {unit.id for unit in packet}
    return {
        "all_support_at_5": support.issubset(rank[:5]),
        "all_support_at_20": support.issubset(rank[:20]),
        "packed_complete": support.issubset(packed),
        "packed_recall": len(support & packed) / len(support),
        "packet_bytes": byte_count,
    }


def summarize(cases, rows):
    grouped = defaultdict(list)
    for case, values in zip(cases, rows, strict=True):
        grouped[case.dataset, case.group].append(values)
    reports = {}
    for family in ("all", *dict.fromkeys(case.dataset for case in cases)):
        selected = [rows for (source, _), rows in grouped.items() if family in ("all", source)]
        reports[family] = {
            "examples": sum(map(len, selected)),
            "groups": len(selected),
            "group_macro": {
                metric: fmean(fmean(row[metric] for row in group) for group in selected)
                for metric in rows[0]
            },
            "question_macro": {
                metric: fmean(row[metric] for group in selected for row in group)
                for metric in rows[0]
            },
        }
    return reports


def run(snapshot, roots, panel_audit):
    import torch

    torch.set_num_interop_threads(1)
    started = perf_counter()
    audit = json.loads(panel_audit.read_text(encoding="utf-8"))
    roster = {TaskKey(**entry) for entry in audit["panels"]["proxy"]["roster"]}
    data = load_multitask_data(roots, per_task=5000, prefer_support=False)
    training = {}
    for case in data.samples:
        if case.split == "train" and key(case) in roster:
            training.setdefault(case.dataset, []).append(case)
    if sum(map(len, training.values())) != len(roster):
        raise ValueError("Training proxy roster could not be reconstructed")
    cases = tuple(
        case
        for family, eligible in training.items()
        for case in _select(eligible, FAMILY_SIZE, f"dense-training/{family}", set())
    )
    print(f"Selected {len(cases)} training examples", flush=True)
    lexical = RankCache(cases)
    print("Built lexical ranks", flush=True)
    policy = {
        "bm25": BASE,
        "char": {**BASE, "ranker": "char"},
        "rrf": {**BASE, "ranker": "word_char", "fusion": "rrf60"},
    }
    encode_started = perf_counter()
    reranker = MeteredMiniLM(snapshot, cpu_threads=4)
    rankings = reranker.rank_many(cases, lexical=lexical)
    encoded = perf_counter()
    print(f"Encoded in {encoded - encode_started:.1f}s", flush=True)

    outcomes = defaultdict(list)
    for case, ranking in zip(cases, rankings, strict=True):
        support = set(case.support_ids)
        units = ranking.history.units
        for name, config in policy.items():
            packet = lexical.packet(case, config)
            outcomes[name].append(
                metrics(
                    support,
                    lexical.candidate_ids(case, config),
                    packet.units,
                    packet.bytes_used,
                )
            )
        lexical_order = {index: rank for rank, index in enumerate(ranking.lexical_shortlist)}
        dense_order = {index: rank for rank, index in enumerate(ranking.dense_shortlist)}
        hybrid = sorted(
            ranking.lexical_shortlist,
            key=lambda index: -(1 / (60 + lexical_order[index]) + 1 / (60 + dense_order[index])),
        )
        outcomes["rrf_candidate_oracle"].append(
            {"all_support_in_union": support.issubset(units[index].id for index in lexical_order)}
        )
        dense_packet = ranking.packet()
        outcomes["dense"].append(
            metrics(
                support,
                ranking.candidate_ids,
                dense_packet.units,
                dense_packet.bytes_used,
            )
        )
        indices = (*hybrid, *ranking.lexical_tail)
        hybrid_rank = _Ranking.from_hits((index, 1.0) for index in indices)
        hybrid_packet = _pack(ranking.history, (hybrid_rank,), BASE)
        outcomes["dense_lexical_rrf"].append(
            metrics(
                support,
                tuple(units[index].id for index in indices),
                hybrid_packet.units,
                hybrid_packet.bytes_used,
            )
        )
    counts = Counter(case.dataset for case in cases)
    group_counts = {
        source: len({case.group for case in cases if case.dataset == source}) for source in counts
    }
    hashes = {}
    for filename in ("model.safetensors", "tokenizer.json"):
        with (snapshot / filename).open("rb") as stream:
            hashes[filename] = file_digest(stream, "sha256").hexdigest()
    return {
        "snapshot": snapshot.name,
        "snapshot_files_sha256": hashes,
        "versions": {
            package: version(package)
            for package in (
                "torch",
                "transformers",
                "huggingface-hub",
                "tokenizers",
                "safetensors",
            )
        },
        "split": "train",
        "roster": [asdict(key(case)) for case in cases],
        "training_proxy_roster_sha256": audit["panels"]["proxy"]["roster_sha256"],
        "candidate_depth_per_channel": CHANNEL_DEPTH,
        "candidate_slots": sum(len(ranking.lexical_shortlist) for ranking in rankings),
        "unique_encoded_texts_including_queries": reranker.texts,
        "model_max_tokens": MAX_TOKENS,
        "torch_cpu_threads": 4,
        "questions": counts,
        "groups": group_counts,
        "seconds": {
            "load_index_and_prepare": encode_started - started,
            "model_load_shortlist_and_encode": encoded - encode_started,
            "encode_only": reranker.encoder_seconds,
            "metric_scoring": perf_counter() - encoded,
        },
        "results": {name: summarize(cases, values) for name, values in outcomes.items()},
        "case_metrics": dict(outcomes),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", required=True, type=Path)
    cli.add_argument("--data-dir", action="append", required=True, type=Path)
    cli.add_argument("--panel-audit", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    report = run(args.snapshot, args.data_dir, args.panel_audit)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {name: metrics["all"] for name, metrics in report["results"].items()},
            indent=2,
        )
    )
