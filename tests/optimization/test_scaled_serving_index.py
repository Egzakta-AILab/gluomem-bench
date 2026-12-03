from datetime import datetime

from gluomem_bench.optimization.multitask_data import ContextUnit, MemorySample
from gluomem_bench.optimization.scaled_rank import RankCache, packet
from gluomem_bench.optimization.scaled_serving_index import CHAR_DENSITY, CharacterHistoryIndex


def test_history_index_matches_individual_and_batch_packets_for_unseen_queries():
    date = datetime(2025, 1, 7)
    units = (
        ContextUnit("oversize", "Café crates " * 430, date, "intro"),
        ContextUnit("precise", "Café café Crate move. Sæther takes the blue crate.", date, "intro"),
        ContextUnit("other", "Move café crates from the blue depot. 2025", date, "elsewhere"),
        ContextUnit("ties-1", "Crate", None, "elsewhere"),
        ContextUnit("ties-2", "Crate", None, "elsewhere"),
        ContextUnit("different", "The cache acquired its first 2025 stamps.", date, "elsewhere"),
    )
    index = CharacterHistoryIndex(units)
    queries = ("Cafés crates", "2025 January crate", "SÆTHER depot", "!!!", "qqq")
    cases = tuple(
        MemorySample("sample", "source", str(i), "shared", "test", query, units)
        for i, query in enumerate(queries)
    )
    expected = tuple(packet(case, CHAR_DENSITY) for case in cases)
    cached = RankCache(cases)
    assert expected == tuple(cached.packet(case, CHAR_DENSITY) for case in cases)
    assert expected == tuple(index.packet(query) for query in queries)
    assert expected == index.packets(iter(queries))
    assert index.retained_posting_bytes() > 0
    assert not CharacterHistoryIndex(()).packet("Crates").ids
