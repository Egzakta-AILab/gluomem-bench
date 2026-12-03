from dataclasses import replace
from datetime import datetime

import pytest

from gluomem_bench.optimization.multitask_controls import (
    has_annotated_support,
    no_memory,
    paired_comparison,
    support_only,
)
from gluomem_bench.optimization.multitask_data import ContextUnit, MemorySample
from gluomem_bench.optimization.multitask_objective import TaskKey
from gluomem_bench.optimization.multitask_search import PROGRAM_BASELINE


def example() -> MemorySample:
    return MemorySample(
        "locomo",
        "single-hop",
        "c1",
        "history",
        "dev",
        "query",
        (
            ContextUnit("a", "été", datetime(2025, 4, 1)),
            ContextUnit("b", "irrelevant"),
            ContextUnit("long", "é" * 3000),
        ),
        ("a", "long"),
        support_kind="turn",
    )


def test_annotated_packet_counts_dates_and_preserves_whole_sources():
    case = example()
    oracle = support_only(case, PROGRAM_BASELINE)
    assert oracle.ids == ("a",)
    assert oracle.text == "[2025-04-01] été\n"
    assert oracle.bytes_used == len(oracle.text.encode("utf-8"))
    assert no_memory(case, PROGRAM_BASELINE).text == ""


def test_annotated_arm_excludes_unanswerable_and_unlabeled_benchmarks():
    case = example()
    assert has_annotated_support(case)
    for variant in (
        replace(case, dataset="longmemeval_s_disjoint", task="abstention"),
        replace(case, dataset="memoryagentbench"),
        replace(case, support_ids=()),
    ):
        assert not has_annotated_support(variant)
        with pytest.raises(ValueError, match="answerable"):
            support_only(variant, PROGRAM_BASELINE)


def test_pairing_uses_only_matching_seed_and_control_questions():
    left = TaskKey("A", "single", "history", "1")
    missing = TaskKey("A", "single", "history", "2")
    control = {left: {"value": 0, "protocol": "native"}}
    seed = {identity: {"value": 1, "protocol": "native"} for identity in (left, missing)}
    report = paired_comparison((left, missing), control, seed)
    assert report["roster"] == 2
    assert report["paired"] == 1
    assert report["seed_minus_control"] == 1
