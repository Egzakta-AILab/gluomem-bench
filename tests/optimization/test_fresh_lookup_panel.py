from dataclasses import replace

from gluomem_bench.optimization.fresh_lookup_panel import _comparison, _round_robin
from gluomem_bench.optimization.multitask_data import ContextUnit, MemorySample
from gluomem_bench.optimization.multitask_live import SOURCES, key


def _sample(dataset, group, index):
    label = f"{dataset}:{group}:{index}"
    return MemorySample(
        dataset,
        str(index % 4),
        label,
        str(group),
        "sealed",
        label,
        (ContextUnit(label, label, session_id=label),),
    )


def test_roster_is_outcome_blind_and_preserves_reserve_groups():
    rows = [
        _sample(dataset, group, index)
        for dataset in SOURCES
        for group in range(3)
        for index in range(16)
    ]
    selected = _round_robin(rows)
    modified = [
        replace(row, gold="changed", support_ids=(row.units[0].id,), support_kind="turn")
        for row in reversed(rows)
    ]
    assert tuple(map(key, selected)) == tuple(map(key, _round_robin(modified)))
    for dataset in SOURCES:
        subset = [row for row in selected if row.dataset == dataset]
        assert len(subset) == 12
        assert len({row.task for row in subset}) == 4
        assert len({row.group for row in subset}) == (
            2 if dataset in {"locomo", "beam_128k"} else 3
        )


def test_content_audit_detects_overlap_under_distinct_native_ids():
    prior = _sample("locomo", 0, 0)
    alias = replace(
        _sample("beam_128k", 1, 1),
        query=prior.query.upper(),
        units=(ContextUnit("alias", "  " + prior.units[0].text.upper(), session_id="alias"),),
    )
    assert _comparison((alias,), (prior,)) == {
        "example_ids": 0,
        "groups": 0,
        "normalized_questions": 1,
        "ordered_histories": 1,
        "ordered_sessions": 1,
    }
