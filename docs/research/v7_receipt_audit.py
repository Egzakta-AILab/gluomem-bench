"""Recompute v7 proposal diagnostics from retained local receipts, without model calls."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

WORKSPACE = Path(__file__).resolve().parents[3]
BENCH = WORKSPACE / "gluomem-bench"
CAMPAIGN = BENCH / "autoresearch/stage3-sealed-261204"
GLM = CAMPAIGN / "glm_53_flash"
SCRATCH = WORKSPACE / "tmp"


def read_jsonl(path):
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def read_rows(path):
    rows = read_jsonl(path)
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Repeated question ID in {path}")
    return by_id


def group_contrast(baseline, comparator, persona_ids, samples, seed):
    if baseline.keys() != comparator.keys():
        raise ValueError("Comparisons require matching question IDs")
    families = defaultdict(lambda: defaultdict(list))
    for qid, a in baseline.items():
        family = a["family"]
        history = (
            persona_ids[int(qid.removeprefix("pm-"))]
            if family == "personamem_held"
            else qid.split(":")[0]
        )
        families[family][history].append(int(a["correct"]) - int(comparator[qid]["correct"]))
    groups = [list(histories.values()) for histories in families.values()]

    def macro(draw):
        # Retain the original question weighting within each family.
        return mean(sum(map(sum, histories)) / sum(map(len, histories)) for histories in draw)

    rng = random.Random(seed)
    estimates = sorted(macro([rng.choices(g, k=len(g)) for g in groups]) for _ in range(samples))
    return {
        "histories": {family: len(histories) for family, histories in families.items()},
        "macro_difference_pp": round(100 * macro(groups), 2),
        "cluster_interval_pp": [
            round(100 * estimates[round(p * samples) - 1], 2) for p in (0.025, 0.975)
        ],
    }


def meeting_diagnostics(rows, packets, meetings, budget):
    counts = Counter()
    l2_sizes, annotated_sizes = [], []
    for qid, row in rows.items():
        if row["family"] != "qmsum_val":
            continue
        history, question = qid.split(":q")
        meeting = meetings[int(history.removeprefix("qm-val-"))]
        questions = [q for q in meeting["specific_query_list"] if str(q.get("answer", "")).strip()]
        regions = questions[int(question)]["relevant_text_span"]
        support = {i for first, last in regions for i in range(int(first), int(last) + 1)}
        turns = [
            f"{t['speaker'].strip()}: {t['content'].strip()}"
            for t in meeting["meeting_transcripts"]
        ]
        positions = defaultdict(list)
        for i, turn in enumerate(turns):
            positions[turn].append(i)
        annotated_bytes = sum(len(turns[i].encode()) + 1 for i in support)
        annotated_sizes.append(annotated_bytes)
        counts["annotated_region_exceeds_full_budget"] += annotated_bytes > budget
        l2 = packets[qid].partition("=== TRANSCRIPT ===\n")[2]
        l2_sizes.append(len(l2.encode()))
        hit = False
        for line in l2.splitlines():
            turn = re.sub(r" \(ref dates: [^)]+\)$", "", line)
            words = len(re.findall(r"\w+", turn.partition(": ")[2]))
            counts["transcript_lines"] += 1
            counts["transcript_lines_at_most_three_words"] += words <= 3
            indices = positions[turn]
            if words >= 5 and len(indices) == 1 and indices[0] in support:
                hit = True
        counts["questions"] += 1
        counts["region_hit_unique_turn_at_least_five_words"] += hit
        counts["incorrect_despite_region_hit"] += hit and not row["correct"]
        counts["correct"] += row["correct"]
    return {
        **counts,
        "median_transcript_bytes": median(l2_sizes),
        "median_annotated_bytes": median(annotated_sizes),
    }


def action_diagnostics():
    # Reuse the campaign's exact source/revision join and field grader.
    sys.path.insert(0, str(BENCH))
    from gluomem_bench.optimization import (
        compact_actions,
        scale_fields_audit,
        scale_fields_transfer,
    )

    corpus, _, labels, packets, _ = compact_actions.inputs("holdout")
    aliases = scale_fields_audit.correction_map(corpus, packets)
    receipt = (
        BENCH
        / "autoresearch/stage2-action-gepa-261204"
        / "gepa_v3_alias_fixed_deepseek/cache/holdout_28991aeb895757.json"
    )
    rows = json.loads(receipt.read_text(encoding="utf-8"))["rows"]
    counts = Counter()
    for row in rows:
        qid = row["id"]
        citations = {
            f: scale_fields_audit.remap(origin, aliases[qid])
            for f, origin in row["citations"].items()
        }
        scorable, matching = scale_fields_transfer.citation_alignment(citations, labels[qid])
        counts["scorable_emitted_citations"] += scorable
        counts["aligned_emitted_citations"] += matching
        counts["exact"] += row["success"]
        counts["exact_with_all_emitted_citations_aligned_including_empty"] += row[
            "success"
        ] and matching == len(citations)
        if row["intent"] == "superseded_record":
            counts["historical_cases"] += 1
            counts["historical_exposed"] += row["history_exposed"]
            counts["historical_exact"] += row["success"]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--actions",
        action="store_true",
        help="Include the action audit using the bench environment",
    )
    args = parser.parse_args()
    if args.samples < 100:
        parser.error("--samples must be at least 100")
    with (SCRATCH / "personamem-v2-transfer/benchmark.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        persona_ids = [row["persona_id"] for row in csv.DictReader(source)]
    packets = json.loads(
        (SCRATCH / "stage3-packets/gluomem_dualloop_v6.json").read_text(encoding="utf-8")
    )["packets"]
    meetings = read_jsonl(SCRATCH / "qmsum-val-83d7768.jsonl")
    glm_rows = {b: read_rows(GLM / f"gluomem_dualloop_v6_b{b}.jsonl") for b in (2048, 4096)}
    controls = {
        "hindsight_same_topk": CAMPAIGN / "ctrl_b_glm/hindsight_4net_maxsim_b4096.jsonl",
        "hindsight": GLM / "hindsight_4net_b4096.jsonl",
        "l2_only": GLM / "gluomem_topk_l2_evolved_b4096.jsonl",
        "mem0": GLM / "mem0_2_2_1_b4096.jsonl",
    }
    report = {
        "samples": args.samples,
        "seed": args.seed,
        "glm_4k_v6_minus_control": {
            name: group_contrast(
                glm_rows[4096], read_rows(path), persona_ids, args.samples, args.seed
            )
            for name, path in controls.items()
        },
        "qmsum": {
            b: meeting_diagnostics(rows, packets[str(b)], meetings, b)
            for b, rows in glm_rows.items()
        },
    }
    if args.actions:
        report["actions"] = action_diagnostics()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
