import itertools

from gluomem_bench.optimization import scale_joint_reflection as reflection


def test_base_reproduces_original_and_join_can_expand_or_restrict_budget():
    for coverage, terms in itertools.product([49, 50, 51], [29, 30, 31]):
        features = dict(query_terms=terms, coverage=coverage, small_bytes=100, small_lines=30)
        assert reflection.small(reflection.BASE, features) == reflection.joint.small(
            reflection.joint.BASE, features
        )
        assert reflection.small(reflection.BASE | {"join": "OR"}, features) == (
            coverage >= 50 or terms < 30
        )


def test_teacher_aggregate_omits_small_strata_and_unlisted_fields():
    strata = [
        {
            "dataset": "test",
            "task": "large",
            "fitness": 0.7,
            "count": 3,
            "missing": 1,
            "source": "this must not be exported",
        },
        {"dataset": "test", "task": "small", "fitness": 1, "count": 2, "missing": 0},
    ]
    report = dict(strata=strata, datasets={"test": 0.8}, short=2, n=5, safety={}, missing=1)
    result = reflection.aggregate(report, {"fitness": 0.7})
    assert result["strata"] == [
        {"family": "test", "task": "large", "utility": 0.7, "n": 3, "missing": 1}
    ]
    assert "source" not in result["strata"][0]
