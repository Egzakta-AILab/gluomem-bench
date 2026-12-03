import json

import numpy as np
import pytest

from gluomem_bench.optimization.multitask_objective import TaskKey, objective


def test_learning_a_large_easy_cell_cannot_mask_small_datasets():
    large = tuple(TaskKey("dialogue", "recall", "same", str(i)) for i in range(40))
    small = (TaskKey("dialogue", "update", "other", "u"), TaskKey("agent", "apply", "g", "p"))
    roster = large + small
    grades = {k: {"value": 1, "protocol": "native"} for k in large}
    result = objective(roster, grades)
    assert result["fitness"] == 0.25
    assert result["pooled_question_mean"] == pytest.approx(40 / 42)
    assert result["missing"] == 2
    assert result["worst_dataset"] == 0


def test_many_questions_from_one_history_and_mixed_protocol():
    a, b, c = (TaskKey("d", "t", g, str(i)) for i, g in enumerate(("a", "a", "b")))
    grades = {k: {"protocol": "p", "value": int(k != c)} for k in (a, b, c)}
    assert objective((a, b, c), grades)["fitness"] == 0.5
    grades[c]["protocol"] = "different"
    with pytest.raises(ValueError, match="drift"):
        objective((a, b, c), grades)


def test_native_ordering_diagnostic_serializes_after_a_zero_score():
    key = TaskKey("ordering", "sequence", "history", "example")
    grade = {"protocol": "tau", "value": np.float64(0), "gold_support_complete": True}
    saved = json.loads(json.dumps(objective((key,), {key: grade})))
    assert saved["strata"][0]["failures"]["failed_with_all_annotated_evidence"] == 1
