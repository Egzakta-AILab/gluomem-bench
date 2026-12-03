import json

from gluomem_bench.optimization import compact_actions as policy


def test_proof_requires_literal_value_and_field_local_status():
    request = {"query": "Use the steel pin for this assembly.", "fields": ["pin"]}
    evidence = [
        {"id": 2, "status": "active", "excerpt": "This assembly uses the steel pin."},
        {"id": 3, "status": "superseded", "excerpt": "This assembly used a brass pin."},
    ]
    assert policy.proof(
        ["steel pin", 2, "This assembly uses the steel pin"], "pin", request, evidence, "active"
    ) == ["steel pin", 2]
    assert (
        policy.proof(
            ["brass pin", 3, "This assembly used a brass pin"], "pin", request, evidence, "active"
        )
        is None
    )
    assert policy.proof(
        ["brass pin", 3, "This assembly used a brass pin"], "pin", request, evidence, "superseded"
    ) == ["brass pin", 3]
    assert (
        policy.proof(
            ["steel pin", 0, "Use the steel pin for this assembly"],
            "pin",
            request,
            evidence,
            "superseded",
        )
        is None
    )
    for item in (
        ["steel pin", 2, "steel pin"],
        ["steel pin", 2, "this other assembly uses the steel pin"],
        ["arbitrary", 2, "This assembly uses the steel pin"],
    ):
        assert policy.proof(item, "pin", request, evidence, "active") is None


def test_bad_proof_is_rechecked_without_offering_prior_text_to_first_pass():
    ask = {
        "query": "Use the correct pin and old bracket.",
        "fields": ["pin", "bracket"],
        "time": "now",
    }
    evidence = [{"id": 1, "status": "active", "excerpt": "The assembly uses a steel pin."}]
    raw = json.dumps(
        {"pin": ["supported", "steel pin", 1, "steel pin"], "bracket": ["prior", None, None, None]}
    )
    assert policy.parse_first(raw, ask, evidence) == {
        "pin": ("ambiguous", None),
        "bracket": ("prior", None),
    }
    first = json.loads(policy.payload(ask, evidence, ask["fields"], "first")[1]["content"])
    assert first["sources"] == evidence
    assert first["fields"] == ["pin", "bracket"]
