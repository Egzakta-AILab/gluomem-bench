import json
from types import SimpleNamespace

import pytest

from gluomem_bench.optimization import unified_public as public
from gluomem_bench.optimization.unified_public_report import compare_pairs


def test_document_budget_preserves_complete_dated_utf8_units():
    units = [
        SimpleNamespace(id="first", timestamp=None, text="word é " * 450),
        SimpleNamespace(id="last", timestamp=None, text="last"),
    ]
    full = units[0].text + "\n"
    pages, retained = public.documents(units, len(full.encode()) + 2)
    assert retained == {"first"}
    assert "".join(pages) == full
    assert max(len(p.encode()) for p in pages) <= 2100


def test_can_grade_finished_family_without_freezing_missing_packets(tmp_path, monkeypatch):
    monkeypatch.setattr(public, "OUT", tmp_path)
    folder = tmp_path / "cognee/by-family/test"
    folder.mkdir(parents=True)
    path = folder / "packets.jsonl"
    packet = {"id": "a", "status": "ok", "text": "memory"}
    path.write_text(json.dumps(packet) + "\n", encoding="utf8")
    roster = {"a": {}, "b": {}}
    assert public.load_native("cognee", roster, True) == {"a": packet}
    with pytest.raises(ValueError, match="Missing"):
        public.load_native("cognee", roster, False)
    pending = {"id": "b", "status": "missing", "text": ""}
    path.write_text("\n".join(map(json.dumps, (packet, pending))) + "\n", encoding="utf8")
    assert public.load_native("cognee", roster, True) == {"a": packet}
    assert public.load_native("cognee", roster, False) == {"a": packet, "b": pending}


def test_partial_credit_compares_only_observed_matched_answers():
    trials = {
        "gluo": {"a": {"value": 0.25}, "b": {"value": 1.0}},
        "mem0": {"a": {"value": 0.5}, "b": {"value": None}},
        "cognee": {"a": {"value": 0.25}, "b": {"value": 0.0}},
    }
    counts = compare_pairs(("a", "b"), trials)
    assert counts["gluo-mem0"] == {"right_higher": 1, "ungraded": 1}
    assert counts["gluo-cognee"] == {"equal": 1, "left_higher": 1}
