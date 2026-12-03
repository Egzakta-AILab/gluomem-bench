"""Compare local first-stage rankers on authorized prior training questions."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from .multitask_data import load_multitask_data
from .multitask_live import SOURCES, key
from .multitask_objective import TaskKey
from .multitask_search import _BM25, _terms

MAX_ROWS = 6
MAX_TURNS = 1800
MAX_CHARS = 1000
RRF_OFFSET = 60
RANKERS = ("bm25", "char_tfidf", "rrf")
DEPTHS = (20, 100)


def _fusion(word, char):
    scores = defaultdict(float)
    for order in (word, char):
        for rank, index in enumerate(order[:100], 1):
            scores[int(index)] += 1 / (RRF_OFFSET + rank)
    return sorted(scores, key=lambda index: (-scores[index], index))


def _bucket():
    return {
        "rows": 0,
        "support_outside_turn_cap": 0,
        "all_support_hits": {name: {depth: 0 for depth in DEPTHS} for name in RANKERS},
    }


def run(manifest, roots):
    from sklearn.feature_extraction.text import TfidfVectorizer

    start = perf_counter()
    data = load_multitask_data(roots, per_task=24, beam_histories=20, prefer_support=False)
    if data.inventory != manifest["dataset_hashes"]:
        raise ValueError("Training corpus inventory disagrees with original manifest")
    train = {key(row): row for row in data.samples if row.split == "train"}
    selected = defaultdict(list)
    for item in manifest["train"]:
        row = train[TaskKey(**item)]
        if row.support_kind == "turn" and row.support_ids and len(selected[row.dataset]) < MAX_ROWS:
            selected[row.dataset].append(row)
    load_seconds = perf_counter() - start
    index_cache = {}
    timing = Counter()
    by_family = {dataset: _bucket() for dataset in SOURCES}
    for family, rows in selected.items():
        for row in rows:
            units = row.units[:MAX_TURNS]
            texts = tuple(unit.text[:MAX_CHARS] for unit in units)
            if texts not in index_cache:
                tick = perf_counter()
                word_index = _BM25(tuple(Counter(_terms(text)) for text in texts))
                timing["bm25_index_seconds"] += perf_counter() - tick
                tick = perf_counter()
                vectorizer = TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
                )
                char_index = vectorizer.fit_transform(texts)
                timing["char_tfidf_index_seconds"] += perf_counter() - tick
                index_cache[texts] = word_index, vectorizer, char_index
            word_index, vectorizer, char_index = index_cache[texts]
            tick = perf_counter()
            word = [index for index, _ in word_index.rank(tuple(dict.fromkeys(_terms(row.query))))]
            timing["bm25_query_seconds"] += perf_counter() - tick
            tick = perf_counter()
            scores = (char_index @ vectorizer.transform([row.query]).T).tocoo()
            hits = zip(scores.row, scores.data, strict=True)
            char = [index for index, _ in sorted(hits, key=lambda hit: (-hit[1], hit[0]))]
            timing["char_tfidf_query_seconds"] += perf_counter() - tick
            tick = perf_counter()
            fused = _fusion(word, char)
            timing["rrf_seconds"] += perf_counter() - tick

            result = by_family[family]
            result["rows"] += 1
            support = set(row.support_ids)
            result["support_outside_turn_cap"] += not support.issubset(unit.id for unit in units)
            for name, order in zip(RANKERS, (word, char, fused), strict=True):
                for depth in DEPTHS:
                    result["all_support_hits"][name][depth] += support.issubset(
                        units[index].id for index in order[:depth]
                    )

    return {
        "source_run": manifest["run"],
        "alternative": "Character word-boundary 3-5 gram TF-IDF cosine with sublinear TF",
        "selection": {
            "description": "First eligible rows in manifest TRAIN order, native turn support only",
            "max_rows_per_family": MAX_ROWS,
            "max_chronological_turns": MAX_TURNS,
            "max_characters_per_turn": MAX_CHARS,
            "rrf_offset": RRF_OFFSET,
            "rrf_inputs_depth": 100,
            "training_roster_sha256": hashlib.sha256(
                json.dumps(
                    [asdict(key(row)) for rows in selected.values() for row in rows]
                ).encode()
            ).hexdigest(),
        },
        "by_family": by_family,
        "timing": {
            "corpus_load_seconds": load_seconds,
            "total_seconds_excluding_imports": perf_counter() - start,
            "unique_histories_indexed": len(index_cache),
            **timing,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.out.write_text(json.dumps(run(manifest, args.data_dir), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
