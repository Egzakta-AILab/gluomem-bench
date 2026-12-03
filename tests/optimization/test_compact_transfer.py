from types import SimpleNamespace

from gluomem_bench.optimization import compact_transfer as compact


def test_sentence_slices_are_literal_with_dated_speaker_context():
    text = "[2026-03-04] Mira: The cedar annex closed. The new room is Étage A."
    pieces = compact.spans(text)
    assert [piece.body for piece in pieces] == [
        "The cedar annex closed.",
        "The new room is Étage A.",
    ]
    for piece in pieces:
        assert text[piece.offset : piece.offset + len(piece.body)] == piece.body
        assert piece.rendered == "[2026-03-04] Mira: " + piece.body + "\n"
        assert piece.size == len(piece.rendered.encode())


def test_sentence_neighbor_expansion_respects_source_order_and_byte_cap():
    turns = {0: compact.spans("Mira: Willow is retired. It moved to Bay C.")}
    linked = compact.Prepared(
        turns, [(1, 1, turns[0][1].size, 0, 1)], frozenset({"bay"}), "", "", 0, 0
    )
    anchor = turns[0][1].rendered
    assert linked.packet(compact.BASE | {"expansion": "linked"}, cap=turns[0][1].size) == anchor
    assert linked.packet(compact.BASE | {"expansion": "none"}) == anchor
    assert linked.packet(compact.BASE | {"expansion": "linked"}) == turns[0][0].rendered + anchor


def test_fixed_character_control_respects_byte_cost_and_source_order():
    history = SimpleNamespace(
        units=[SimpleNamespace(text="é"), SimpleNamespace(text="a"), SimpleNamespace(text="b")],
        sizes=[3, 2, 2],
        min_size=2,
    )
    ranked = SimpleNamespace(hits=lambda: iter([(2, 9), (0, 8), (1, 1)]))
    assert compact.char_packet(history, ranked, 4) == "a\nb\n"
    assert compact.char_packet(history, ranked, 5) == "é\nb\n"
