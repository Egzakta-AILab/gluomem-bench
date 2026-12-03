"""Audit paired decisions against the same reader supplied with source-level annotations."""

import math
import random
from collections import Counter

from . import campaign
from .chrono_reader import read_json, rows
from .decision_reader import FRESH, grade_answer, question_index
from .unified_actions import OUT, packets


def diagnose(name):
    folder = OUT / name
    originals = read_json(folder / "scores.json")
    answers = {
        r["key"]: r["answer"]
        for f in (OUT / "actions", folder)
        for r in rows(f / "responses.jsonl")
    }
    gold = read_json(FRESH / "holdout-gold.json")
    rec = {}
    changes = []
    for r in originals:
        ident = r["id"]
        ans = answers.get(r["answer_key"], "")
        fixed = grade_answer(ans, gold[ident])
        if (
            fixed["success"] != r["success"]
            or fixed["stale_or_withdrawn_output"] != r["stale_or_withdrawn_output"]
        ):
            changes.append(
                {
                    "arm": r["arm"],
                    "id": ident,
                    "old_success": r["success"],
                    "new_success": fixed["success"],
                }
            )
        rec[r["arm"], ident] = {
            **r,
            **fixed,
            "phrase_match": r["kind"] == "ordinary"
            and " ".join(str(gold[ident]["values"].get("answer", "")).casefold().split())
            in " ".join(ans.casefold().split()),
        }

    def tally(a, kind):
        ids = [
            i for (arm, i), v in rec.items() if arm == a and (kind == "all" or v["kind"] == kind)
        ]
        out = {
            x: sum(rec[a, i][x] for i in ids)
            for x in (
                "success",
                "stale_or_withdrawn_output",
                "false_abstentions",
                "unsafe_fills",
                "phrase_match",
            )
        }
        out["requests"] = len(ids)
        transition = Counter()
        reasons = {}
        for i in ids:
            v, ref = rec[a, i]["success"], rec["oracle", i]["success"]
            if not v:
                reason = (
                    "fixed_with_annotated_evidence"
                    if ref
                    else "still_wrong_with_annotated_evidence"
                )
            else:
                reason = "both_correct" if ref else "native_correct_oracle_wrong"
            transition[reason] += 1
            reasons[i] = reason
        return {**out, "transitions": dict(transition), "case_transitions": reasons}

    by_arm = {
        a: {kind: tally(a, kind) for kind in ("action", "ordinary", "all")}
        for a in ("gluo", "mem0", "cognee", "oracle", "empty")
    }
    campaign.write_json(
        folder / "value-audit.json",
        {
            "change": "Forbidden values matched only in decoded JSON values, not property names.",
            "changes": changes,
            "systems": by_arm,
        },
    )
    native = packets()
    questions = question_index(read_json(FRESH / "holdout.json"))
    systems = ("gluo", "mem0", "cognee")
    actions = [i for i in questions if rec["gluo", i]["kind"] == "action"]
    availability = {}
    for arm in systems:
        cases = {}
        for i in actions:
            if rec[arm, i]["success"]:
                continue
            expected = {k: v for k, v in gold[i]["values"].items() if isinstance(v, str)}
            context = [native[arm][i]["text"], questions[i]["query"]]
            missing = [
                k
                for k, v in expected.items()
                if not any(
                    " ".join(v.casefold().split()) in " ".join(t.casefold().split())
                    for t in context
                )
            ]
            cases[i] = {
                "positive_fields": len(expected),
                "fields_without_literal_value": missing,
                "source_control_passed": rec["oracle", i]["success"],
            }
        availability[arm] = cases
    clusters = {}
    for i in actions:
        clusters.setdefault(gold[i]["history"], []).append(i)
    rng = random.Random(3171)
    pairs = {}
    for a, b in (("gluo", "mem0"), ("gluo", "cognee"), ("mem0", "cognee")):
        deltas = [
            (sum(int(rec[a, i]["success"]) - int(rec[b, i]["success"]) for i in ids), len(ids))
            for ids in clusters.values()
        ]
        samples = []
        for _ in range(10000):
            sample = rng.choices(deltas, k=len(deltas))
            samples.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
        samples.sort()
        pairs[f"{a}-{b}"] = {
            "difference": sum(d for d, _ in deltas) / len(actions),
            "cluster_bootstrap_95": [
                samples[math.floor(0.025 * len(samples))],
                samples[math.ceil(0.975 * len(samples)) - 1],
            ],
        }
    campaign.write_json(
        folder / "paired-diagnosis.json",
        {
            "action_requests": len(actions),
            "independent_fixture_histories": len(clusters),
            "paired_action_success": pairs,
            "native_failures_literal_availability": availability,
            "interpretation": (
                "A value in the request or packet can belong to another owner or condition. "
                "Absence can reflect paraphrasing. No serving policy sees these labels."
            ),
        },
    )
    return by_arm


if __name__ == "__main__":
    for mode in ("actions", "neutral"):
        if (OUT / mode / "scores.json").exists():
            diagnose(mode)
