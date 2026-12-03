from gluomem_bench.optimization.compact_cross_rerank import TOP, pack, rerank
from gluomem_bench.optimization.multitask_data import ContextUnit


class TestTokenizer:
    def count(self, value):
        return len(value.split())


def test_reranker_only_reorders_frozen_shortlist_and_keeps_tail():
    original = list(range(TOP + 4))
    logits = {i: float(i) for i in original[:TOP]}
    reranked = rerank(original, logits)
    assert set(reranked[:TOP]) == set(original[:TOP])
    assert reranked[TOP:] == original[TOP:]
    assert reranked[0] != original[0]


def test_source_pack_keeps_intact_dated_turns_in_original_order():
    units = tuple(ContextUnit(str(i), f"[2025-01-02] Ana: turn {i}") for i in range(4))
    tokenizer = TestTokenizer()
    packet, selected, count = pack(units, [3, 1, 2, 0], [4] * 4, 8, 1000, tokenizer)
    assert selected == [1, 3]
    assert count == 8
    assert packet == units[1].text + "\n" + units[3].text + "\n"
