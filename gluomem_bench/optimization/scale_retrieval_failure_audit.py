"""Offline attribution for frozen public reader outcomes."""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict

from .chrono_reader import rows, sha
from .multitask_live import key
from .scale_retrieval_live import ARMS, plans
from .scale_retrieval_panels import OUT
from .scale_retrieval_study import write

ELIGIBLE = {"single-hop", "single-session-user", "single-session-assistant"}
GENERIC = {"yes", "no", "unknown", "none", "not sure", "n/a", "nothing", "not mentioned"}
WORDS = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*", flags=re.UNICODE)
MISSING = "native_answer_literal_absent"
RETAINED = "native_answer_turn_retained"
AMBIGUOUS = "answer_literal_without_complete_turn"
UNKNOWN = "outside_conservative_attribution_scope"
TECHNICAL = "native_grade_unavailable"
LABELS = {
    MISSING: "The packet omits the short literal found in the annotated source.",
    RETAINED: "The packet retains the complete annotated answer-bearing turn.",
    AMBIGUOUS: "The short reference appears without the complete annotated turn.",
    UNKNOWN: "The native label does not admit conservative literal attribution.",
    TECHNICAL: "The saved reader outcome lacks a usable native grade.",
}


def norm(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def contains(text, literal):
    return re.search(r"(?<!\w)" + re.escape(literal) + r"(?!\w)", text) is not None


def assess(case, packet):
    """Use an exact observable anchored to one uniquely identified native support turn."""
    if case.task not in ELIGIBLE or case.support_kind != "turn":
        return UNKNOWN
    answer = norm(case.gold).strip(" .!?")
    if (
        not answer
        or answer in GENERIC
        or len(answer) > 48
        or not 1 <= len(WORDS.findall(answer)) <= 5
        or re.search(r"[;,/\n]", case.gold)
        or contains(norm(case.query), answer)
    ):
        return UNKNOWN
    support_ids = set(case.support_ids)
    source = [unit for unit in case.units if unit.id in support_ids]
    if len(source) != len(support_ids) or len({unit.id for unit in source}) != len(support_ids):
        return UNKNOWN
    texts = [norm(unit.text) for unit in source]
    # Ignore speaker prefixes to avoid attributing names found only in metadata.
    matching = [text for text in texts if contains(re.sub(r"^[^:]{1,35}:\s+", "", text), answer)]
    if len(matching) != 1:
        return UNKNOWN
    text = matching[0]
    served = norm(packet)
    if not contains(served, answer):
        return MISSING
    if contains(served, text):
        return RETAINED
    return AMBIGUOUS


def main():
    plan, jobs = plans()
    graded = {r["request"]: r for r in rows(OUT / "answer-grades.jsonl")}
    if len(graded) != plan["unique_requests"]:
        raise ValueError("Answer panel incomplete")
    cases = defaultdict(dict)
    by_arm = defaultdict(Counter)
    for row in plan["requests"]:
        signature, arm = row["request"], row["arm"]
        case, payload = jobs[signature]
        packet = json.loads(payload[-1]["content"])["memory"]
        if len(packet.encode()) != row["packet_bytes"]:
            raise ValueError("Replayed packet differs from frozen length")
        grade = graded[signature]["value"]
        attribution = assess(case, packet)
        identity = sha(asdict(key(case)))[:16]
        cases[identity][arm] = (grade, attribution, case.dataset, case.task)
        count = by_arm[arm]
        count["planned"] += 1
        count["literal_eligible"] += attribution != UNKNOWN
        if grade is None:
            count["technical_ungraded"] += 1
        else:
            count["native_graded"] += 1
            if grade < 1:
                count["below_full_native_credit"] += 1
                count[attribution] += 1
    losses = Counter()
    examples = defaultdict(list)
    transitions = Counter()
    for identity, arms in cases.items():
        candidate, attribution, family, task = arms["candidate"]
        char, char_attribution, _, _ = arms["char_density"]
        if candidate is None or char is None:
            losses["unpaired_missing_grade"] += 1
            continue
        losses["complete_pairs"] += 1
        if candidate >= char:
            continue
        losses["candidate_lower_score"] += 1
        losses[attribution] += 1
        transitions[f"{attribution} / {char_attribution}"] += 1
        examples[attribution].append(
            {
                "case_hash": identity,
                "corpus": family,
                "task": task,
                "failure_class": LABELS[attribution],
                "char_evidence_class": char_attribution,
            }
        )
    count_keys = (
        "planned",
        "native_graded",
        "technical_ungraded",
        "literal_eligible",
        "below_full_native_credit",
        MISSING,
        RETAINED,
        AMBIGUOUS,
        UNKNOWN,
    )
    write(
        "failure-audit.json",
        {
            "plan_sha256": sha(plan),
            "attribution_limits": {
                "eligible": (
                    "Short single-hop or single-session references absent from the "
                    "question and found verbatim in exactly one annotated support turn."
                ),
                "missing": ("The packet omits the literal. Alternative support may exist."),
                "retained": (
                    "A score can fall despite retention of the complete answer-bearing turn. "
                    "Reader or grading error is possible. This cannot "
                    "establish evidence sufficiency or distinguish reader behavior from grading."
                ),
                "unknown": "Other tasks require semantic or multi-source evidence examination.",
                "scores": "Below-full scores include partial credits. Paired losses use "
                "a strictly lower native numeric score and require both grades.",
            },
            "classes": LABELS,
            "by_arm": {a: {k: by_arm[a][k] for k in count_keys} for a in ARMS},
            "hybrid_losses_vs_char": dict(losses),
            "hybrid_vs_char_packet_evidence_transitions_among_losses": dict(transitions),
            "examples_by_hybrid_failure_class": dict(examples),
        },
    )
    print(dict(losses))


if __name__ == "__main__":
    main()
