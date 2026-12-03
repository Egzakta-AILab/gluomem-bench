import json
from dataclasses import asdict

import pytest

from gluomem_bench.optimization import scale_probe
from gluomem_bench.optimization.discovery_loop import MANUAL_BASELINE
from gluomem_bench.optimization.evaluation import load_workload


@pytest.mark.parametrize("lane", scale_probe.LANES)
def test_history_generator_is_a_nested_prefix_without_grading_inputs(lane):
    case = load_workload("dev")[0]
    small, small_ids = scale_probe.grow_history(case.input, lane, 5)
    large, large_ids = scale_probe.grow_history(case.input, lane, 12)
    assert small_ids < large_ids
    assert len(large_ids) == 24
    assert large.facts[: len(small.facts)] == small.facts
    assert large.sources[: len(small.sources)] == small.sources
    assert large.request == case.input.request
    assert large.as_of == case.input.as_of
    assert scale_probe.grow_history(case.input, lane, 5) == (small, small_ids)
    assert case.expected.propositions


def test_paired_scale_report_uses_only_dev_and_keeps_guards_active(tmp_path, monkeypatch):
    path = tmp_path / "result.json"
    path.write_text(
        json.dumps({"search": {"winner": {"policy": asdict(MANUAL_BASELINE)}}}),
        encoding="utf-8",
    )
    called = []

    def tracking_loader(split):
        called.append(split)
        return load_workload(split)

    monkeypatch.setattr(scale_probe, "load_workload", tracking_loader)
    report = scale_probe.run_scale_probe(path, (0, 30), repeats=2)
    assert called == ["dev"]
    assert report["case_count"] == 17
    assert len(report["points"]) == 6
    for point in report["points"]:
        assert point["paired_task_success"]["ties"] == 17
        assert point["paired_task_success"]["delta_winner_minus_manual"] == 0
        assert point["winner"]["latency_samples"] == 34

    indexed = {
        (point["lane"], point["added_records_per_search_lane_per_case"]): point["winner"]
        for point in report["points"]
    }
    guarded = indexed["guarded", 30]
    assert guarded["added_records_in_ranked_candidates"] == 0
    assert guarded["added_records_in_selected_context"] == 0
    assert not any(guarded["gate_counts"].values())
    assert guarded["work_units"] > indexed["guarded", 0]["work_units"]
    assert guarded["task_success"] == indexed["guarded", 0]["task_success"]
    assert indexed["topic_collisions", 30]["added_records_in_ranked_candidates"] > 0
    assert (
        indexed["topic_collisions", 30]["task_success"]
        < indexed["topic_collisions", 0]["task_success"]
    )
