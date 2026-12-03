import json

from gluomem.search.sources import RecallSource, format_source_evidence

from gluomem_bench.optimization import scale_fields, scale_fields_audit, scale_fields_transfer


def test_field_citations_keep_native_revision_clock_and_literal_span():
    witness = RecallSource(34, "event", 2, "ref", "msg", "assistant", "2025-01-02T00:00:00Z",
                           'Room café | "blue".', 0, 20)
    evidence = scale_fields.parse_evidence(
        "Unverified text ignored\nSuperseded historical evidence | "
        + format_source_evidence(witness, event_time="2025-01-01")
    )
    assert evidence == [{
        "id": 1, "source": ["event", 2], "status": "superseded", "role": "assistant",
        "observed": "2025-01-02T00:00:00Z", "event_date": "2025-01-01", "excerpt": witness.verbatim_span,
    }]


def test_reject_unknown_citation_partial_word_non_enum_and_boolean():
    request = {"query": "Choose teal.", "fields": ["room", "badge", "door", "key", "color"],
               "argument_enums": {"badge": ["gold", "silver"]}}
    evidence = [{"id": 1, "excerpt": "Arrow Loft, indigo badge, bluebell door, brass key"}]
    proposal = {"room": ["Arrow Loft", 1], "badge": ["indigo", 1], "door": ["blue", 1],
                "key": ["brass", True], "color": ["teal", 0]}
    expected = {"room": ["Arrow Loft", 1], "badge": None, "door": None,
                "key": None, "color": ["teal", 0]}
    assert scale_fields.validate(json.dumps(proposal), request, evidence) == expected
    assert scale_fields.validate(json.dumps(proposal | {"extra": None}), request, evidence) is None


def test_agreement_and_repair_distinguish_equal_values_from_equal_witnesses():
    draft = {"room": ["Arrow Loft", 1], "badge": None, "key": ["brass", 1]}
    check = {"room": ["arrow loft", 1], "badge": ["gray", 2], "key": ["brass", 2]}
    assert scale_fields.combine(draft, check, "repair") == check
    assert scale_fields.combine(draft, check, "agreement") == {
        "room": ["Arrow Loft", 1], "badge": None, "key": None,
    }


def test_pointer_alias_uses_prior_correction_with_matching_source_text_and_clock():
    steps = [
        {"op": "write", "source": "booking", "text": "First room."},
        {"op": "correct", "source": "booking", "text": "Second room.", "time": "2026-01-01T12:00:00Z"},
        {"op": "ask", "id": "q"},
    ]
    row = {"source": ["correction:abc", 1], "excerpt": "Second room.", "event_date": "2026-01-01T12:00:00"}
    aliases = scale_fields_audit.correction_map({"histories": [{"steps": steps}]}, {"q": {"evidence": [row]}})
    assert aliases == {"q": {"correction:abc": ["booking", 2]}}
    assert scale_fields_audit.remap(row["source"], aliases["q"]) == ["booking", 2]


def test_citations_cannot_attach_request_authority_to_an_unknown_sibling_field():
    label = {"values": {"room": "Arrow Loft", "tag": None, "badge": "indigo"},
             "field_witness_revisions": {"room": {"booking": 2}, "tag": {}, "badge": {}},
             "temporal_intent": "current_instruction"}
    citations = {"room": ["booking", 1], "tag": "request", "badge": "request"}
    assert scale_fields_transfer.citation_alignment(citations, label) == (3, 1)
