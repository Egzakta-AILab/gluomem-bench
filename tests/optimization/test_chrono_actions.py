import json

import pytest

from gluomem_bench.optimization.chrono_actions import generate, grade, messages


def test_fresh_histories_and_omitted_values_do_not_leak_to_reader():
    train, train_gold = generate("train", 10)
    final, final_gold = generate("holdout", 12)
    assert len(train_gold) == 90 and len(final_gold) == 108
    assert not (train_gold.keys() & final_gold.keys())
    assert (
        len(
            {h["workflow"] for h in final["histories"]}
            - {h["workflow"] for h in train["histories"]}
        )
        == 3
    )
    for history in final["histories"]:
        times = [s["time"] for s in history["steps"]]
        assert sorted(times) == times and len(set(times)) == len(times)
        for s in history["steps"]:
            if s["op"] != "ask":
                continue
            payload = json.loads(messages(s["query"], "")[-1]["content"])
            assert set(payload) == {"request", "memory"}
            target = final_gold[s["id"]]
            assert grade(json.dumps(target["values"]), target)["success"]


def test_grading_requires_all_and_only_requested_fields_and_preserves_null():
    target = {"values": {"gate": None, "wrap": "linen"}, "forbidden": ["old gate"]}
    assert grade('{"gate":null,"wrap":" LINEN "}', target)["success"]
    assert not grade('{"wrap":"linen"}', target)["success"]
    assert not grade('{"gate":null,"wrap":"linen","old":null}', target)["success"]
    assert grade('{"gate":"old gate","wrap":"linen"}', target)["stale_or_withdrawn_output"]
    assert not grade("unknown", target)["valid_schema"]


def test_packet_limit_is_utf8_bytes():
    messages("request", "é" * 2048)
    with pytest.raises(ValueError):
        messages("request", "é" * 2049)


def test_forbidden_terms_match_decoded_values_and_leave_schema_keys_alone():
    from gluomem_bench.optimization.decision_reader import grade_answer

    target = {"values": {"round_token_approval": None}, "forbidden": ["round"]}
    correct = '{"round_token_approval": null}'
    for scorer in (grade, grade_answer):
        assert scorer(correct, target)["success"]
        assert scorer(correct, target, legacy=True)["stale_or_withdrawn_output"]
        assert not scorer(correct, target, legacy=True)["success"]
        assert scorer(r'{"round_token_approval":"\u0072ound tokens"}', target)[
            "stale_or_withdrawn_output"
        ]
        assert not scorer('{"round_token_approval":"surrounding tokens"}', target)[
            "stale_or_withdrawn_output"
        ]
        assert scorer('{"round_token_approval":{"details":["Round tokens"]}}', target)[
            "stale_or_withdrawn_output"
        ]
        malformed = scorer("round tokens", target)
        assert not malformed["valid_schema"]
        assert not malformed["success"]
        assert not malformed["stale_or_withdrawn_output"]

    diagnostic = grade_answer(correct, target)
    assert diagnostic["correct_unknowns"] == diagnostic["unknown_slots"] == 1
    assert diagnostic["unsafe_fills"] == diagnostic["false_abstentions"] == 0
    assert grade_answer('{"round_token_approval":"round tokens"}', target)["unsafe_fills"] == 1


def test_score_sensitivity_changes_only_provable_schema_key_errors():
    from gluomem_bench.optimization.unified_search_sensitivity import _correct

    target = {"values": {"round_token_approval": None}, "forbidden": ["round"]}
    receipt = {
        "status": "scored",
        "valid_schema": True,
        "correct_slots": 1,
        "slots": 1,
        "stale_or_withdrawn_output": True,
        "value": 0,
    }
    assert _correct(receipt, target)
    assert not _correct(dict(receipt, correct_slots=0), target)
    assert not _correct(dict(receipt, valid_schema=False), target)
    assert not _correct(dict(receipt, stale_or_withdrawn_output=False), target)
    assert not _correct(receipt, dict(target, values={"approval": None}))
    assert not _correct(receipt, dict(target, values={"round_token_approval": "round tokens"}))
