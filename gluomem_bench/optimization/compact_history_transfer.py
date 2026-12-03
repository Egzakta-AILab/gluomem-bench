"""Evidence-only transfer to the eight other original LoCoMo conversations."""

import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, quantiles
from time import perf_counter

import numpy as np

from gluomem_bench.bench.adapters import make_adapter
from gluomem_bench.config import load_config

from . import campaign
from . import compact_semantic_bridge as gemma
from . import scale_native_bridge as bridge
from . import scale_native_replay as native
from . import scaled_rank as rank
from .chrono_reader import sha
from .conversation_transfer import STOP
from .multitask_data import _turn_units
from .multitask_search import _BM25, _terms

OUT = gemma.OUT.parent / "history-transfer"
EXCLUDE = {"conv-44", "conv-47"}
BUDGETS = {2048: "gemma_hybrid_2048", 4096: "gemma_hybrid_4096"}
METRICS = ("turn_recall", "any_support", "all_support")


def metric(rows):
    return {
        "questions": len(rows),
        "support_turn_targets": sum(r["targets"] for r in rows),
        "support_turn_hits": sum(r["hits"] for r in rows),
        **{measure: fmean(r[measure] for r in rows) for measure in METRICS},
    }


def bootstrap(records, candidate, reference, measure, seed):
    paired = defaultdict(list)
    for row in records:
        a, b = row["scores"][candidate], row["scores"][reference]
        paired[row["history"]].append(a[measure] - b[measure])
    deltas = {history: fmean(data) for history, data in sorted(paired.items())}
    means = list(deltas.values())
    rng = random.Random(seed)
    if len(means) > 1:
        samples = [fmean(rng.choices(means, k=len(means))) for _ in range(8000)]
        bounds = quantiles(samples, n=40)
        uncertainty = [bounds[0], bounds[-1]]
    else:
        uncertainty = None
    return {
        "history_equal_delta": fmean(means),
        "conditional_paired_history_ci95": uncertainty,
        "history_deltas": deltas,
    }


def run():
    cfg = load_config(
        {"dspy.model": "deepseek-flash", "benchmark.datasets_dir": str(native.ARCHIVE / "data")}
    )
    adapter = make_adapter("locomo", cfg)
    adapter.verify()
    if adapter.sha != native.DATASET_HASH:
        raise ValueError("Pinned LoCoMo data changed")
    source = {
        c.conv_id: rank._dated(_turn_units(c))
        for c in adapter.conversations()
        if c.conv_id not in EXCLUDE
    }
    if len(source) != 8:
        raise ValueError("Expected eight histories external to the compact iteration's panel")
    sample = defaultdict(list)
    for row in adapter.load():
        if row.conv_id in source:
            sample[row.conv_id].append(row)
    design = {
        "dataset_sha": adapter.sha,
        "external_histories": sorted(source),
        "excluded_histories": sorted(EXCLUDE),
        "semantic_design_sha": sha(gemma.freeze_design()),
        "implementation_sha": bridge.file_sha(Path(__file__)),
        "source_sha": {g: sha([(u.id, u.text) for u in us]) for g, us in source.items()},
        "reference_eligibility": (
            "Nonempty native evidence list with every distinct turn ID occurring exactly once "
            "within its own history. Any unresolved pointer excludes the question."
        ),
        "arms": {
            "gemma": "Frozen dated full-turn Gemma 0.90/0.65 with same-session adjacent spread",
            "character": "Fixed character-density rank with source-ordered whole turns",
            "word": "Max-normalized BM25 and same-session adjacent spread, no dense score",
        },
        "native_annotated_references_only": True,
        "hosted_requests": 0,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    gemma.sdk.frozen(OUT / "protocol.json", design)
    model = gemma.LocalEncoder()
    eligible = []
    totals, performance = {}, {}
    for group, units in source.items():
        unique = Counter(u.id for u in units)
        counts = Counter(events=len(units), official=len(sample[group]))
        active = []
        for case in sample[group]:
            evidence = frozenset(case.evidence)
            if not evidence:
                counts["absent_annotation"] += 1
            elif any(unique[i] != 1 for i in evidence):
                counts["unresolvable_annotation"] += 1
            else:
                active.append((case, evidence))
        counts["eligible"] = len(active)
        totals[group] = dict(counts)
        if not active:
            continue
        context = rank._History.build(units)
        passages = [u.text for u in units]
        queries = tuple(dict.fromkeys(c.question for c, _ in active))
        emb, build = model.encode("Document", passages)
        vectors, query_perf = model.encode("SearchQuery", queries)
        rms = rank._rank_group(context, queries, ("char",))
        sparse = _BM25([Counter(_terms(text)) for text in passages])
        baseline = {}
        scan = perf_counter()
        for q, vector in zip(queries, vectors, strict=True):
            words = set(_terms(q))
            lexical = np.zeros(len(units))
            for i, score in sparse.rank(tuple(sorted(words - STOP or words))):
                lexical[i] = score
            if lexical.max() > 0:
                lexical /= lexical.max()
            dense = emb @ vector
            options = {}
            for budget, arm in BUDGETS.items():
                weights = {"gemma": gemma.ARMS[arm][1], "word": 0}
                for name, weight in weights.items():
                    packet, indices = gemma.pack(
                        units, context.sizes, lexical, dense, weight=weight, budget=budget
                    )
                    if len(packet.encode()) > budget:
                        raise ValueError("Whole-turn Gemma packet exceeds cap")
                    options[f"{name}_{budget}"] = frozenset(units[i].id for i in indices)
                _, indices = bridge.char_pack(context, rms[q]["char"], budget)
                options[f"character_{budget}"] = frozenset(units[i].id for i in indices)
            baseline[q] = options
        performance[group] = {
            "embedding_documents": build,
            "embedding_questions": query_perf,
            "local_retrieval_seconds": perf_counter() - scan,
        }
        for row, evidence in active:
            scores = {}
            for arm, selected in baseline[row.question].items():
                hits = len(evidence & selected)
                scores[arm] = {
                    "targets": len(evidence),
                    "hits": hits,
                    "turn_recall": hits / len(evidence),
                    "any_support": bool(hits),
                    "all_support": hits == len(evidence),
                }
            eligible.append(
                {
                    "history": group,
                    "task": row.category_name,
                    "case_hash": sha(str(row.id))[:16],
                    "scores": scores,
                }
            )
        print(group, dict(counts), flush=True)
    arms = tuple(eligible[0]["scores"])
    subgroups = {"all": eligible}
    for task in sorted({r["task"] for r in eligible}):
        subgroups[f"task/{task}"] = [r for r in eligible if r["task"] == task]
    for group in source:
        for task in (None, *sorted({r["task"] for r in eligible if r["history"] == group})):
            records = [
                r for r in eligible if r["history"] == group and (not task or r["task"] == task)
            ]
            if records:
                subgroups[f"history/{group}" + (f"/{task}" if task else "")] = records
    strata = {
        name: {arm: metric([r["scores"][arm] for r in records]) for arm in arms}
        for name, records in subgroups.items()
    }
    comparisons = {}
    for budget in BUDGETS:
        for baseline in ("character", "word"):
            a, b = f"gemma_{budget}", f"{baseline}_{budget}"
            comparisons[f"{a}/{b}"] = {
                name: {measure: bootstrap(records, a, b, measure, 2041) for measure in METRICS}
                for name, records in subgroups.items()
                if not name.startswith("history/")
            }
    campaign.write_json(OUT / "case-results.json", eligible)
    campaign.write_json(
        OUT / "result.json",
        {
            "protocol_sha": sha(design),
            "histories": totals,
            "performance": performance,
            "strata": strata,
            "paired": comparisons,
            "scope": "Evidence retrieval only. No answer or judge was called.",
            "new_provider_cost": 0,
        },
    )


if __name__ == "__main__":
    run()
