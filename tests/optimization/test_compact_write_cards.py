from datetime import UTC, datetime

from gluomem_bench.optimization.compact_write_card_repair import extract_objects
from gluomem_bench.optimization.compact_write_cards import card_index, pack, qualify
from gluomem_bench.optimization.multitask_data import ContextUnit


def test_write_qualification_and_current_source_visibility_are_independent():
    unit = ContextUnit(
        "turn-1", "Ana: I visited my sister on Sunday.", datetime(2025, 1, 1, tzinfo=UTC)
    )
    candidates = [
        {"turn": "turn-1", "quote": "I visited my sister on Sunday."},
        {"turn": "turn-1", "quote": "I visited my brother on Sunday."},
        {"turn": "retired", "quote": "I visited my sister on Sunday."},
    ]
    accepted, rejected = qualify(candidates, {unit.id: unit})
    assert len(accepted) == 1
    assert rejected["unsupported_quote"] == 1
    assert rejected["unverified_turn_pointer"] == 1
    assert (
        card_index((unit,), accepted)[0].text == "[2025-01-01] Ana: I visited my sister on Sunday."
    )
    assert card_index((), accepted) == ()
    edited = ContextUnit(unit.id, "Ana: I visited my niece on Monday.")
    assert card_index((edited,), accepted) == ()


def test_packer_respects_shared_token_budget_when_adding_original_passages():
    passages = tuple(ContextUnit(str(n), text) for n, text in enumerate(("one two", "three four")))
    assert pack(passages, (0, 1), lambda text: len(text.split()), cap=3) == (["one two"], 2)
    assert pack(
        passages, (0, 1), lambda text: len(text.split()), prefix=("prefix",), used_tokens=1, cap=3
    ) == (["prefix", "one two"], 3)


def test_retry_salvages_only_complete_typed_source_cards():
    truncated = (
        '{"cards":[{"turn":"d1","quote":"I visited my sister on Sunday."},'
        '{"turn":"d2","quote":"I visited'
    )
    assert extract_objects(truncated) == [{"turn": "d1", "quote": "I visited my sister on Sunday."}]
