from gluomem_bench.optimization.adaptive_budget import BASE, Observation, coverage, train
from gluomem_bench.optimization.multitask_objective import TaskKey


def test_coverage_counts_distinct_casefolded_terms():
    assert coverage("Did Zoë, Zoë, walk?", "ZOË Did sit.") == 2 / 3
    assert coverage("I?", "") == 1


def outcome(value, tokens):
    return Observation({"value": value, "protocol": "native"}, tokens, tokens)


def test_training_routes_only_when_it_beats_both_fixed_choices_within_budget():
    small = "small"
    keys = tuple(TaskKey("source", "task", "group", str(i)) for i in range(10))
    features = {item: 0.1 if i < 2 else 0.7 for i, item in enumerate(keys)}
    results = {
        BASE: {item: outcome(1 if i < 2 else 0.8, 100) for i, item in enumerate(keys)},
        small: {item: outcome(0.4 if i < 2 else 1, 80) for i, item in enumerate(keys)},
    }
    selection = train(results, features, small)
    assert selection["policy"] == {"threshold": 0.2}
    selected = selection["thresholds"][0]["result"]
    assert selected["reader_tokens"] == 840
    assert selected["routes"] == {BASE: 2, small: 8}

    results[small] = {item: outcome(0.4, 80) for item in keys}
    assert train(results, features, small)["policy"] == {"fixed": BASE}

    results[small] = {item: outcome(1, 80) for item in keys}
    assert train(results, features, small)["policy"] == {"fixed": small}
