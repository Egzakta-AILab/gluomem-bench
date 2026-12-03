from gluomem_bench.optimization.multitask_data import ContextUnit
from gluomem_bench.optimization.passage_fusion import FusionIndex, Passage, Policy, pack


def test_shared_evidence_gets_both_votes_under_utf8_budget():
    first = Passage(0, 4, "blue")
    shared = Passage(5, 8, "café")
    last = Passage(9, 13, "late")
    assert pack(((first, shared), (last, shared)), Policy(0.5), budget=5) == "café"


def test_overlapping_spans_and_repeated_text_are_only_served_once():
    first = Passage(0, 12, "packet alpha")
    part = Passage(7, 12, "alpha")
    duplicate = Passage(16, 28, "packet alpha")
    earlier = Passage(-6, -1, "other")
    assert pack(((first, part), (duplicate, earlier)), Policy(0.5)) == "other\npacket alpha"


def test_fusion_aligns_bounded_turn_fragments_and_serves_only_source_text():
    units = (
        ContextUnit("a", "[2026-01-01] Anna: " + "some distractor words " * 90 + " violet chair"),
        ContextUnit("b", "[2026-01-02] Ben: the green ladder arrived"),
    )
    index = FusionIndex(units, ("violet chair",))
    result = pack(index.ranks("violet chair"), Policy(0.5))
    assert "violet chair" in result
    assert len(result.encode("utf8")) <= 4096
