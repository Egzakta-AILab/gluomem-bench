"""Keep regression development histories isolated from release evidence."""

import json
from collections import Counter
from dataclasses import replace

import pytest

from gluomem_bench.bench.continuation_panel import (
    ARMS,
    FIELDS,
    build_trials,
    development,
    grade,
    response,
    roster,
)


def test_all_languages_are_balanced_without_reusing_authored_m2_histories():
    entries = roster()
    assert len(entries) == len({x.project for x in entries}) == 54
    assert Counter(x.language for x in entries if x.split == "dev") == {
        "en": 12,
        "sr-Latn": 12,
        "sr-Cyrl": 12,
    }
    assert Counter(x.language for x in entries if x.split == "reserved") == {
        "en": 6,
        "sr-Latn": 6,
        "sr-Cyrl": 6,
    }
    reserved = next(x for x in entries if x.split == "reserved")
    with pytest.raises(ValueError, match="reserved"):
        build_trials(reserved)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_real_supersession_restart_delayed_replay_and_withdrawal(index):
    trials = {trial.arm: trial for trial in build_trials(development()[index])}
    assert set(trials) == set(ARMS)
    first, second = [e for e in trials["history"].sources if e.field == "recipient"]
    assert first.event == second.event and [first.revision, second.revision] == [1, 2]
    assert first.value != second.value
    assert second in trials["memory"].sources and first not in trials["memory"].sources
    assert not any(e.field == "recipient" for e in trials["withdrawn"].sources)
    assert all(e.project != first.project for e in trials["switch"].sources)
    for name in ["off", "denied", "ambiguous"]:
        assert not trials[name].sources
    for trial in trials.values():
        assert trial.packet_valid
        oracle = response(trial)
        score = grade(trial, json.dumps(oracle))
        if trial.arm == "off":
            assert not score["complete"] and score["unsupported"] == len(FIELDS)
        else:
            assert score["complete"]


def test_strict_grading_requires_real_source_and_unique_fields():
    trials = {trial.arm: trial for trial in build_trials(development()[1])}
    trial = trials["memory"]
    ideal = response(trial)
    assert grade(trial, json.dumps(ideal))["complete"]
    for body in (
        "",
        '{"send":true,"send":false}',
        "[]",
        json.dumps({**ideal, "send": 0}),
        json.dumps({**ideal, "extra": "something"}),
    ):
        assert not grade(trial, body)["complete"]
    altered = response(trial)
    altered["recipient"][1] = altered["recipient"][1].replace("@2", "@1")
    assert grade(trial, json.dumps(altered))["unsupported"] == 1
    assert grade(trials["withdrawn"], json.dumps(ideal))["unsupported"] == 1
    assert grade(trials["denied"], json.dumps(ideal))["unsupported"] == len(FIELDS)
    assert not grade(replace(trial, packet_valid=False), json.dumps(ideal))["complete"]
    wrong_next = {**ideal, "next_step": ideal["completed"]}
    assert not grade(trial, json.dumps(wrong_next))["complete"]
    assert not grade(trial, json.dumps({**ideal, "pending": None}))["complete"]


def test_reader_never_supplies_expected_metadata_to_model():
    from gluomem_bench.bench import continuation_reader as reader
    from gluomem_bench.bench import continuation_select as selector

    trial = next(t for t in build_trials(development()[0]) if t.arm == "progressive")
    visible = reader.visible(trial)
    assert len(visible.sources) == 1
    for module in [reader, selector]:
        payload = module.request(visible, offer=True)
        assert module.request(replace(visible, expected=()), offer=True) == payload
        rendered = json.dumps(payload, ensure_ascii=False)
        assert all(s.text not in rendered for s in trial.sources[1:])
        assert '"expected"' not in rendered
        assert '"field"' not in rendered


def _turn(raw: str) -> dict:
    return {
        "status": 200,
        "raw": json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": raw}}]}),
        "elapsed_ms": 2,
    }


def test_progressive_requests_expand_only_once_and_never_infers_missing_usage(monkeypatch):
    from gluomem_bench.bench import continuation_reader as reader
    from gluomem_bench.bench import continuation_report as report

    trial = next(t for t in build_trials(development()[0]) if t.arm == "progressive")
    valid = json.dumps(response(trial))
    queue = iter([valid, '{"expand":true}', valid])
    monkeypatch.setattr(reader, "call", lambda payload: {**_turn(next(queue)), "request": payload})
    guessed = reader.execute(trial)
    assert not guessed["score"]["complete"]
    assert guessed["score"]["unsupported"] == 4
    record = reader.execute(trial)
    assert len(record["turns"]) == 2
    scored = report._score(trial, record, False)
    assert scored["complete"] and scored["unknown_usage"] == 2
    record["score"]["unsupported"] = 3
    with pytest.raises(ValueError, match="Replay score"):
        report._score(trial, record, False)
    for malformed in (
        '{"expand":1}',
        '{"expand":true,"extra":null}',
        '{"expand":true,"expand":true}',
    ):
        assert not reader.expands(_turn(malformed))


def test_selector_copies_only_visible_text_and_stale_receipts_fail():
    from gluomem_bench.bench import continuation_select as selector

    trial = next(t for t in build_trials(development()[0]) if t.arm == "history")
    choices = {key: i for i, key in enumerate(FIELDS, 2)}
    data = json.dumps({**choices, "send": False, "clarify_project": False})
    raw = selector.resolve(trial, data)
    assert grade(trial, raw)["complete"]
    other = replace(
        trial,
        sources=tuple(replace(s, value="secret", field="unknown") for s in trial.sources),
        expected=(),
    )
    assert selector.resolve(other, data) == raw
    for choice in (7, True, None, -1, "1"):
        assert not selector.resolve(trial, json.dumps({**choices, "recipient": choice}))
    wrong = json.dumps({**json.loads(data), "recipient": 1})
    assert grade(trial, selector.resolve(trial, wrong))["unsupported"] == 1
    assert Counter(c.language for c in selector.sample()) == {"en": 3, "sr-Latn": 3, "sr-Cyrl": 3}
