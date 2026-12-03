from datetime import datetime

from gluomem_bench.optimization.multitask_data import ContextUnit, MemorySample
from gluomem_bench.optimization.multitask_live import dated_units
from gluomem_bench.optimization.multitask_search import PROGRAM_BASELINE, retrieve
from gluomem_bench.optimization.second_lookup import second_packet


def _case(units):
    return MemorySample("test", "test", "id", "group", "train", "Where is the greenhouse?", units)


def test_preserves_baseline_and_follows_reply_and_rare_link_within_session():
    date = datetime.fromisoformat("2001-03-02T00:00:00+00:00")
    case = _case(
        (
            ContextUnit("anchor", "Alex: I found the greenhouse through Marigold.", date, "s1"),
            ContextUnit("reply", "Pat: It is behind the museum.", date, "s1"),
            ContextUnit("filler", "Pat: I took a train somewhere.", date, "s1"),
            ContextUnit("linked", "Pat: Marigold left the key upstairs.", date, "s1"),
            ContextUnit("outside", "Pat: Attended a recital.", date, "s2"),
            ContextUnit("outside2", "Pat: Bought new shoes.", date, "s3"),
        )
    )
    base = retrieve(case.query, dated_units(case), PROGRAM_BASELINE)
    packet = second_packet(case, PROGRAM_BASELINE)
    assert set(base.ids) <= set(packet.ids)
    assert packet.ids == ("anchor", "reply", "linked")
    assert packet.text.count("[2001-03-02]") == len(packet.ids)
    assert packet.bytes_used == len(packet.text.encode("utf-8"))


def test_rejects_oversized_replies_and_does_not_cross_session_boundaries():
    case = _case(
        (
            ContextUnit(
                "anchor", "Alex: I found the greenhouse through Marigold.", session_id="s1"
            ),
            ContextUnit("oversized", "Pat: " + "é" * 512, session_id="s1"),
            ContextUnit("boundary", "Pat: I bought eggs.", session_id="s2"),
            ContextUnit("disconnected", "Pat: Marigold left a clue.", session_id="s1"),
        )
    )
    base = retrieve(case.query, dated_units(case), PROGRAM_BASELINE)
    assert second_packet(case, PROGRAM_BASELINE) == base


def test_unknown_session_does_not_expand():
    case = _case(
        (
            ContextUnit("anchor", "Alex: I found the greenhouse."),
            ContextUnit("reply", "Pat: It is behind the museum."),
        )
    )
    base = retrieve(case.query, dated_units(case), PROGRAM_BASELINE)
    assert second_packet(case, PROGRAM_BASELINE) == base


def test_accounts_for_utf8_and_line_breaks_at_both_exact_caps():
    anchor_prefix = "Alex: greenhouse "
    reply_prefix = "Pat: Nearby "
    anchor = anchor_prefix.ljust(2047, ".")
    reply = reply_prefix + "é" * ((1023 - len(reply_prefix)) // 2)
    reply += "." * (1023 - len(reply.encode("utf-8")))
    case = _case(
        (
            ContextUnit("anchor", anchor, session_id="s1"),
            ContextUnit("reply", reply, session_id="s1"),
        )
    )
    base = retrieve(case.query, dated_units(case), PROGRAM_BASELINE)
    packet = second_packet(case, PROGRAM_BASELINE)
    assert base.bytes_used == 2048
    assert packet.bytes_used == len(packet.text.encode("utf-8")) == 3072
    assert packet.text == f"{anchor}\n{reply}\n"
