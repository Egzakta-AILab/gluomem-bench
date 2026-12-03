"""Local evidence diagnosis for public confirmation. No hosted requests."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from gluomem_bench.optimization import campaign, scaled_rank, turn_policy_trial as trial
from gluomem_bench.optimization.chrono_reader import rows, sha
from gluomem_bench.optimization.multitask_live import key

OUT = Path(__file__).resolve().parent
FOLDER = trial.OUT / "confirmation"
ARM = "anchor-4096-short"
RANKS = {
    "word": scaled_rank.BASE,
    "char_density": scaled_rank.BASE | {"ranker": "char", "pack": "density"},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalized(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def grams(text, sizes):
    tokens = normalized(text)
    for n in sizes:
        yield from zip(*(tokens[i:] for i in range(n)))


def witnesses(units, target_ids):
    """Index unique source-local phrases only for annotated units."""
    by_unit = {}
    occurrences = Counter()
    for unit in units:
        if unit.id not in target_ids:
            continue
        length = len(normalized(unit.text))
        if length >= 3:
            by_unit[unit.id] = set(grams(unit.text, (min(length, 5),)))
    candidates = set().union(*by_unit.values())
    sizes = {len(phrase) for phrase in candidates}
    for unit in units:
        for phrase in grams(unit.text, sizes):
            if phrase in candidates:
                occurrences[phrase] += 1
    return {
        source: {phrase for phrase in found if occurrences[phrase] == 1}
        for source, found in by_unit.items()
    }


def measure(packet, support, mapping):
    wanted = {source: mapping.get(source, set()) for source in support}
    sizes = {len(phrase) for phrases in wanted.values() for phrase in phrases}
    served = {phrase for line in packet.splitlines() for phrase in grams(line, sizes)}
    found = [len(tokens & served) for tokens in wanted.values()]
    return {
        "eligible_units": len(wanted),
        "measurable_units": sum(bool(tokens) for tokens in wanted.values()),
        "units_hit": sum(bool(count) for count in found),
        "distinct_support_ngrams_found": sum(found),
        "distinct_support_ngrams_available": sum(map(len, wanted.values())),
    }


def exact_reference_visible(case, packet, eligible):
    if case.dataset not in {"locomo", "longmemeval_s_disjoint"}:
        return None
    tokens = normalized(case.gold)
    if len(tokens) < 2 or len(tokens) > 24:
        return None
    reference = " " + " ".join(tokens) + " "
    supported = any(
        reference in (" " + " ".join(normalized(unit.text)) + " ")
        for unit in case.units if unit.id in eligible
    )
    return supported and any(
        reference in (" " + " ".join(normalized(line)) + " ") for line in packet.splitlines()
    )


def case_groups(cases):
    groups = defaultdict(list)
    for case in cases:
        groups[id(case.units)].append(case)
    return groups.values()


def packet_audit(comparisons):
    plan = read(FOLDER / "plan.json")
    expected = {r["example"]: r for r in plan["requests"] if r["arm"] == ARM and r["dataset"] != "everyday"}
    cases, _ = trial.split("confirmation")
    public = [c for c in cases if c.dataset != "everyday"]
    if len(public) != 448 or len(expected) != 448:
        raise ValueError("Public confirmation roster does not contain 448 cases")
    evidence = []
    for members in case_groups(public):
        target_ids = {
            source for case in members if case.support_kind == "turn" for source in case.support_ids
        }
        source_index = trial.TurnIndex("\n".join(trial.dated(u) for u in members[0].units))
        witness = witnesses(members[0].units, target_ids) if target_ids else {}
        present = Counter(u.id for u in members[0].units)
        for case in members:
            record = expected[case.id]
            case_key = asdict(key(case))
            if any(record[n] != value for n, value in case_key.items()):
                raise ValueError("Replayed case differs from frozen acquisition")
            packet = source_index.packet(case.query, expand=False, max_bytes=4096)
            if sha(packet) != record["packet_sha"] or len(packet.encode()) != record["bytes"]:
                raise ValueError(f"Reconstructed packet differs from paid request: {case.id}")
            support = case.support_ids if case.support_kind == "turn" else ()
            eligible = tuple(source for source in support if present[source] == 1)
            arms = {"turn": measure(packet, eligible, witness) if eligible else None}
            for arm, policy in RANKS.items():
                if comparisons and eligible:
                    other = scaled_rank.packet(case, policy).text
                    arms[arm] = measure(other, eligible, witness)
            evidence.append(case_key | {
                "request": record["request"], "packet_sha": record["packet_sha"],
                "annotated_turns": len(support), "eligible_turns": len(eligible),
                "annotated_sessions": len(case.support_session_ids),
                "exact_reference_visible": exact_reference_visible(case, packet, eligible),
                "retrieval": arms,
            })
    campaign.write_json(OUT / "cases.json", evidence)


def fraction(row):
    return row["distinct_support_ngrams_found"] / row["distinct_support_ngrams_available"]


def acquisition_join():
    evidence = read(OUT / "cases.json")
    grades = {r["request"]: r for r in rows(FOLDER / "grades.jsonl")}
    grouped = defaultdict(list)
    joined = []
    for item in evidence:
        grade = grades.get(item["request"], {})
        group = item["dataset"]
        grouped[group].append(item)
        joined.append(item | {
            "grade_value": grade.get("value"), "grade_status": grade.get("status"),
            "grade_metric": grade.get("metric"),
        })
    aggregate = {}
    for family, items in grouped.items():
        subset = [c for c in joined if c["dataset"] == family]
        grade_missing = sum(c["grade_status"] != "scored" for c in subset)
        arms = {}
        for arm in ("turn", *RANKS):
            pooled = [c["retrieval"].get(arm) for c in items]
            measurable = [r for r in pooled if r and r["distinct_support_ngrams_available"]]
            if measurable:
                arms[arm] = {
                    "measurable_cases": len(measurable),
                    "any_support": sum(bool(r["units_hit"]) for r in measurable),
                    "all_eligible_units_touched": sum(
                        r["units_hit"] == r["eligible_units"] for r in measurable
                    ),
                    "mean_support_ngram_recall": fmean(map(fraction, measurable)),
                }
        strata = defaultdict(list)
        for row in subset:
            m = row["retrieval"]["turn"]
            name = (
                "unmeasurable" if not m or not m["distinct_support_ngrams_available"] else
                "no_hit" if not m["units_hit"] else
                "all_eligible_touched" if m["units_hit"] == m["eligible_units"] else "partial"
            )
            strata[name].append(row)
        grade_strata = {}
        for name, group in strata.items():
            values = [c["grade_value"] for c in group if c["grade_status"] == "scored"]
            grade_strata[name] = {
                "cases": len(group), "scored": len(values),
                "zero": sum(v == 0 for v in values), "positive_below_full": sum(0 < v < 1 for v in values),
                "full": sum(v == 1 for v in values), "mean": fmean(values) if values else None,
            }
        high = [
            row for row in strata["all_eligible_touched"]
            if fraction(row["retrieval"]["turn"]) >= 0.8
        ]
        high_values = [row["grade_value"] for row in high if row["grade_status"] == "scored"]
        exact = [row for row in high if row.get("exact_reference_visible")]
        exact_scores = [row["grade_value"] for row in exact if row["grade_status"] == "scored"]
        aggregate[family] = {
            "cases": len(items), "turn_annotated": sum(bool(c["annotated_turns"]) for c in items),
            "all_annotated_turns_eligible": sum(
                c["annotated_turns"] > 0 and c["annotated_turns"] == c["eligible_turns"] for c in items
            ),
            "session_only_annotations": sum(
                bool(c["annotated_sessions"]) and not c["annotated_turns"] for c in items
            ),
            "no_turn_or_session_annotation": sum(
                not c["annotated_turns"] and not c["annotated_sessions"] for c in items
            ),
            "unscored_or_missing": grade_missing,
            "grade_status": dict(Counter(row["grade_status"] or "pending" for row in subset)),
            "scored_metrics": dict(Counter(
                row["grade_metric"] for row in subset if row["grade_status"] == "scored"
            )),
            "retrieval": arms, "grades_by_turn_witness": grade_strata,
            "all_turns_touched_at_least_80pct_support_ngrams": {
                "cases": len(high), "scored": len(high_values),
                "zero": sum(value == 0 for value in high_values),
                "below_full": sum(value < 1 for value in high_values),
                "mean": fmean(high_values) if high_values else None,
            },
            "high_coverage_with_literal_reference": {
                "applies": family in {"locomo", "longmemeval_s_disjoint"},
                "cases": len(exact), "scored": len(exact_scores),
                "zero": sum(value == 0 for value in exact_scores),
            },
        }
    campaign.write_json(OUT / "joined.json", joined)
    campaign.write_json(OUT / "summary.json", {
        "plan_sha256": hashlib.sha256((FOLDER / "plan.json").read_bytes()).hexdigest(),
        "grade_file_sha256": hashlib.sha256((FOLDER / "grades.jsonl").read_bytes()).hexdigest(),
        "arm": ARM, "family": aggregate,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("packets", "compare", "join"))
    stage = parser.parse_args().stage
    if stage != "join":
        packet_audit(stage == "compare")
    acquisition_join()


if __name__ == "__main__":
    main()
