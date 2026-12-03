from gluomem_bench.optimization.efficient_reader import TRAIN, select_finalists


def test_selection_enforces_token_and_cost_targets_before_ranking_quality():
    quality = {name: {"fitness": 0.5} for name in TRAIN}
    quality["concise4k"]["fitness"] = 0.9
    quality["compact2k"]["fitness"] = 0.55
    spend = {name: {"tokens": 100, "micros": 100} for name in TRAIN}
    spend["compact2k"] = {"tokens": 80, "micros": 90}
    spend["concise4k"] = {"tokens": 80, "micros": 110}
    result = select_finalists(quality, spend)
    assert result["eligible"] == ["compact2k"]
    assert result["selected"] == ["compact2k", "concise4k"]
    assert result["arms"] == ["seed4k", "manual4k", "budget2k", "compact2k", "concise4k"]


def test_budget_control_is_evaluated_once_if_selected():
    quality = {name: {"fitness": 0.4} for name in TRAIN}
    quality["budget2k"]["fitness"] = 0.6
    spend = {name: {"tokens": 100, "micros": 100} for name in TRAIN}
    spend["budget2k"] = {"tokens": 70, "micros": 70}
    assert select_finalists(quality, spend)["arms"].count("budget2k") == 1
