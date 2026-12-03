from dataclasses import replace
from datetime import datetime

import pytest

from gluomem_bench.optimization.compact_evidence import compact_packet
from gluomem_bench.optimization.multitask_data import ContextUnit, MemorySample
from gluomem_bench.optimization.multitask_live import dated_units
from gluomem_bench.optimization.multitask_search import PROGRAM_BASELINE, retrieve


def test_oversized_relevant_turn_preserves_local_context_without_counting_as_complete():
    case = MemorySample(
        "fixture",
        "task",
        "row",
        "history",
        "train",
        "What color was the bicycle?",
        (
            ContextUnit("short", "Ana: My first bicycle was a loaner."),
            ContextUnit(
                "long",
                "Ana: "
                + "Filler sounds. " * 100
                + "The bicycle was burgundy. I bought it last spring. "
                + "More filler sounds. " * 100,
                datetime(2025, 4, 1),
            ),
        ),
        ("long",),
    )
    baseline = retrieve(case.query, dated_units(case), budget_bytes=320)
    packet = compact_packet(case, PROGRAM_BASELINE, budget_bytes=320)

    assert "burgundy" not in baseline.text
    assert "[2025-04-01] Ana: ..." in packet.text
    assert "The bicycle was burgundy. I bought it last spring." in packet.text
    assert packet.text.index("loaner") < packet.text.index("burgundy")
    assert packet.bytes_used == len(packet.text.encode("utf-8")) <= 320
    assert packet.ids == ("short",)
    assert packet.fragment_ids == ("long",)
    changed = replace(case, support_ids=("short",), gold="different", instructions="act")
    assert compact_packet(changed, PROGRAM_BASELINE, budget_bytes=320) == packet


def test_contiguous_excerpt_honors_utf8_budget_and_handles_tiny_or_negative_caps():
    case = MemorySample(
        "fixture",
        "task",
        "row",
        "history",
        "train",
        "pédalé",
        (ContextUnit("a", "Zoë: " + "X" * 300 + " pédalé à Noël " + "Z" * 300),),
    )
    packet = compact_packet(case, PROGRAM_BASELINE, budget_bytes=117)
    assert "pédalé à Noël" in packet.text
    assert packet.bytes_used == len(packet.text.encode("utf-8")) <= 117
    assert packet.ids == ()
    assert compact_packet(case, PROGRAM_BASELINE, budget_bytes=0).text == ""
    with pytest.raises(ValueError, match="nonnegative"):
        compact_packet(case, PROGRAM_BASELINE, budget_bytes=-1)


def test_whole_turn_packing_matches_baseline_when_all_turns_fit_individually():
    case = MemorySample(
        "fixture",
        "task",
        "row",
        "history",
        "train",
        "bicycle burgundy",
        (
            ContextUnit("one", "bicycle burgundy " * 16),
            ContextUnit("two", "bicycle " * 18),
            ContextUnit("three", "burgundy"),
        ),
    )
    baseline = retrieve(case.query, dated_units(case), budget_bytes=320)
    packet = compact_packet(case, PROGRAM_BASELINE, budget_bytes=320)

    assert (packet.text, packet.ids, packet.bytes_used) == (
        baseline.text,
        baseline.ids,
        baseline.bytes_used,
    )
    assert packet.fragment_ids == ()
