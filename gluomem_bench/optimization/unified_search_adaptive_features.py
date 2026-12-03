"""Local confidence features for the archived, exact word and character packets."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

from .campaign import write_json
from .multitask_data import load_multitask_data
from .multitask_live import digest, key
from .multitask_objective import TaskKey
from .multitask_search import _terms
from .scaled_panels import _provenance
from .scaled_rank import _dated, _History, _pack, _rank_group
from .unified_search import DEFAULT_FRESH, _key, public_manifest
from .unified_search_actions import ROOT, chronology, read, sha

LOCAL = Path.home() / "AppData/Local/gluomem-evaluations"
ROOTS = (
    ROOT.parent / "tmp/deepseek-suite-50/data",
    LOCAL / "qwen-suite-20261016/data",
    LOCAL / "comprehensive-20261017/beam",
    LOCAL / "comprehensive-20261017/mab",
)
ACT = ROOT / "autoresearch/chrono-product-261203"
ACTION_INPUTS = {
    "discovery": ACT / "train.json",
    "validation": ACT / "holdout.json",
    "confirmation": DEFAULT_FRESH / "holdout.json",
}
PANEL_AUDIT = ROOT / "autoresearch/scaled-search-261203/audit.json"


def features(query, word, char, word_rank, char_rank):
    """Only retrieval data available before the single reader call."""
    query_terms = set(_terms(query))
    covered = set(_terms(word.text)) & query_terms
    word_top, char_top = set(word_rank.indices[:8]), set(char_rank.indices[:8])
    touched = word_top | char_top
    agreement = len(word_top & char_top)
    lead = word_rank.scores
    return {
        "disagreement": round(100 * (len(touched) - agreement) / max(1, len(touched))),
        "coverage_gap": round(100 * (len(query_terms) - len(covered)) / max(1, len(query_terms))),
        "word_uncertainty": round(100 * lead[1] / lead[0])
        if len(lead) > 1
        else int(not lead) * 100,
        "word_bytes": word.bytes_used,
        "char_bytes": char.bytes_used,
    }


def generate(phases, out, roots=ROOTS):
    manifest = public_manifest()
    public = {_key(row): phase for phase in phases for row in manifest["rosters"][phase]}
    data = load_multitask_data(roots, per_task=5000, beam_histories=20, prefer_support=False)
    if _provenance(data.inventory) != _provenance(read(PANEL_AUDIT)["dataset_hashes"]):
        raise ValueError("Archived corpus provenance has changed")
    cases = {key(row): row for row in data.samples if key(row) in public}
    if cases.keys() != public.keys():
        raise ValueError("Could not find every frozen public case in the pinned inputs")
    selected = defaultdict(list)
    for index, case in cases.items():
        selected[id(case.units)].append((index, public[index], case))
    for phase in phases:
        for case in chronology(ACTION_INPUTS[phase]):
            selected[id(case.units)].append((key(case), phase, case))
    output = defaultdict(list)
    policies = manifest["rank_policies"]
    for group in selected.values():
        first = perf_counter_ns()
        history = _History.build(_dated(group[0][2].units))
        queries = tuple(dict.fromkeys(case.query for _, _, case in group))
        ranks = _rank_group(history, queries, ("word", "char"))
        rank_ns = perf_counter_ns() - first
        for index, phase, case in group:
            begin = perf_counter_ns()
            channels = ranks[case.query]
            word = _pack(history, (channels["word"],), policies["base"])
            char = _pack(history, (channels["char"],), policies["gepa"])
            signals = features(case.query, word, char, channels["word"], channels["char"])
            output[phase].append(
                {
                    **asdict(index),
                    "signals": signals,
                    "word_sha256": digest(word.text),
                    "char_sha256": digest(char.text),
                    "batch_rank_shared_ns": rank_ns // len(group),
                    "dual_packet_features_ns": perf_counter_ns() - begin,
                }
            )
    for phase in phases:
        write_json(
            out / f"{phase}-features.json",
            {
                "action_source_sha256": sha(ACTION_INPUTS[phase]),
                "public_audit_sha256": sha(PANEL_AUDIT),
                "cases": sorted(output[phase], key=lambda row: row["example"]),
            },
        )


def index_features(out, phase):
    return {
        TaskKey(*(row[item] for item in ("dataset", "task", "group", "example"))): row
        for row in read(out / f"{phase}-features.json")["cases"]
    }
