from types import SimpleNamespace

import numpy as np

from gluomem_bench.optimization import compact_semantic_bridge as bridge


def test_neighbor_boost_is_bound_to_the_original_session():
    units = [
        SimpleNamespace(text="First", session_id="a"),
        SimpleNamespace(text="Anchor", session_id="a"),
        SimpleNamespace(text="Unrelated", session_id="b"),
    ]
    sizes = [len(unit.text.encode()) + 1 for unit in units]
    got, chosen = bridge.pack(
        units, sizes, np.zeros(3), np.array([0, 1, 0]), weight=0.9, budget=100
    )
    assert chosen == [0, 1]
    assert got == "First\nAnchor\n"


def test_dense_sparse_weights_and_whole_turn_byte_cap():
    units = [
        SimpleNamespace(text="Étage", session_id="a"),
        SimpleNamespace(text="Shed", session_id="b"),
    ]
    sizes = [len(unit.text.encode()) + 1 for unit in units]
    lexical = np.array([0, 1])
    dense = np.array([1, 0])
    assert bridge.pack(units, sizes, lexical, dense, weight=0.9, budget=7) == ("Étage\n", [0])
    assert bridge.pack(units, sizes, lexical, dense, weight=0.9, budget=6) == ("Shed\n", [1])
    assert bridge.pack(units, sizes, lexical, dense, weight=0.1, budget=7) == ("Shed\n", [1])
