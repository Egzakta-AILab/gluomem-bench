from gluomem_bench.optimization.conversation_transfer import TurnIndex, date_mentions, units


def test_exact_pages_reconstruct_multiline_turns_and_plain_lines():
    pages = [
        "[2024-03-01] Robin: This is a",
        " whole turn.\nA continuation.\n[2024-03-01] Lee: Yes.\n",
    ]
    turns = units("".join(pages))

    assert [turn.text for turn in turns] == [
        "[2024-03-01] Robin: This is a whole turn.\nA continuation.",
        "[2024-03-01] Lee: Yes.",
    ]
    assert [turn.speaker for turn in turns] == ["robin", "lee"]
    assert [turn.text for turn in units("A fact.\nAnother fact.\n")] == [
        "A fact.",
        "Another fact.",
    ]


def test_adjacent_turn_expansion_respects_the_date_boundary():
    same_day = "[2024-03-01] Lee: That cost $42."
    other_day = "[2024-03-02] Lee: The garden is closed."
    direct = "[2024-03-01] Robin: We bought a telescope yesterday."
    index = TurnIndex("\n".join([direct, same_day, other_day]))

    assert index.packet("telescope", expand=False) == direct
    assert index.packet("telescope", expand=True) == "\n".join([direct, same_day])


def test_date_metadata_can_recall_a_turn_without_a_lexical_hit():
    direct = "[2024-03-01] Robin: We bought a telescope yesterday."
    index = TurnIndex(direct)

    assert date_mentions("march 1st, 2024; 2024-03-01; april 31, 2024") == {"2024-03-01"}
    assert index.packet("March 1, 2024", expand=True) == direct


def test_packet_respects_utf8_budget_and_keeps_source_order():
    first = "antenna " + "ș" * 100
    second = "antenna antenna"
    index = TurnIndex("\n".join([first, second]))

    assert index.packet("antenna", expand=False, max_bytes=50) == second
    assert index.packet("antenna", expand=True, max_bytes=0) == ""
    assert index.packet("antenna", expand=True) == "\n".join([first, second])
    assert all(unit.size <= 1001 for unit in units("é" * 1001))
