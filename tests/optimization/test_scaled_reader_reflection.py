import sqlite3
from contextlib import closing

import pytest

from gluomem_bench.optimization import campaign, metering
from gluomem_bench.optimization.multitask_objective import TaskKey, objective
from gluomem_bench.optimization.scaled_campaign_report import robustness
from gluomem_bench.optimization.scaled_reader_reflection import (
    _BoundedTeacherLedger,
    _discovery_seed_report,
    _gepa,
)


def _meter(tmp_path, transport):
    path = tmp_path / "calls.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            """CREATE TABLE calls (id INTEGER PRIMARY KEY, job TEXT, task TEXT, actual INTEGER,
               held INTEGER, prompt INTEGER, completion INTEGER)"""
        )
    ledger = metering.Ledger(path, "test-reflection", 1_550_000, "test")
    return metering.MeteredModel(
        role="teacher",
        key="test",
        model=campaign.TEACHER,
        rates=campaign.TEACHER_RATES,
        client=transport,
        ledger=_BoundedTeacherLedger(ledger, 100_000),
    )


def test_bounded_proxy_runs_canonical_post_settlement_sku_verification(tmp_path):
    requests = []

    def transport(url, body, credential):
        requests.append(body)
        return {
            "id": f"response-{len(requests)}",
            "model": campaign.TEACHER,
            "status": "completed",
            "usage": {"input_tokens": 124, "output_tokens": 25},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "Reader"}]}],
        }

    teacher = _meter(tmp_path, transport)
    for _ in range(2):
        assert teacher(
            [{"role": "user", "content": "Counted aggregate"}], max_output_tokens=50
        ) == ("Reader")
    with pytest.raises(RuntimeError, match="attempt budget exhausted"):
        teacher([{"role": "user", "content": "Counted aggregate"}], max_output_tokens=50)
    assert len(requests) == 2


def test_raising_transport_is_never_retried_by_gepa(tmp_path):
    provider_calls = []

    def transport(*_):
        provider_calls.append(1)
        raise OSError("ambiguous provider failure")

    teacher = _meter(tmp_path, transport)
    key = TaskKey("family", "task", "group", "item")
    seed = objective((key,), {key: {"value": 0.5, "protocol": "test"}})

    def reflect(*_):
        return teacher([{"role": "user", "content": "Counted aggregate"}], max_output_tokens=50)

    def evaluate(*_):
        pytest.fail("Ambiguous provider failure must not lead to a discovery evaluation")

    winner, report = _gepa("seed", seed, ["seed"], evaluate, reflect, tmp_path)
    assert winner == "seed"
    assert report["proposals"][0]["status"] == "dispatch_error"
    assert len(provider_calls) == 1


def test_cached_and_new_grades_get_identical_robustness(tmp_path):
    keys = (
        TaskKey("a", "task", "group", "a"),
        TaskKey("b", "task", "group", "b"),
    )
    grades = {
        key: {"value": value, "protocol": "test"}
        for key, value in zip(keys, (0.3, 0.9), strict=True)
    }
    native = objective(keys, grades)
    cached = {**native, "fitness": robustness(native), "macro_fitness": native["fitness"]}
    assert robustness(_discovery_seed_report(cached)) == robustness(native)
    prompts = iter(
        (
            "Read the supplied records to answer each part of the requested task.",
            "Answer in the requested format using records to resolve the details.",
        )
    )
    winner, details = _gepa(
        "seed",
        _discovery_seed_report(cached),
        ["seed"],
        lambda *_: objective(keys, grades),
        lambda *_: next(prompts),
        tmp_path,
    )
    assert winner == "seed"
    assert all(candidate["robust"] == robustness(native) for candidate in details["scored"])
