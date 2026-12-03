"""Regression checks for overlap grouping and native-only retrieval labels."""

from types import SimpleNamespace

from gluomem_bench.optimization.multitask_data import _components, _lme, load_multitask_data


def _row(qid, session, content, *, has_answer=False):
    return {
        "question_id": qid,
        "question": f"Question {qid}",
        "question_type": "knowledge-update",
        "answer": "This grading text does not enter the index",
        "haystack_session_ids": [session],
        "haystack_dates": ["2023/04/10 (Mon) 23:07"],
        "haystack_sessions": [[{"role": "user", "content": content, "has_answer": has_answer}]],
        "answer_session_ids": [session],
    }


def _adapter(*rows):
    return SimpleNamespace(_raw_questions=lambda: rows, _raw=rows)


def test_components_join_transitively_and_keep_unshared_members_separate():
    assert _components(
        {
            "b": {"session:b", "session:a"},
            "c": {"session:b"},
            "a": {"session:a"},
            "independent": {"session:c"},
        }
    ) == {"a": "a", "b": "a", "c": "a", "independent": "independent"}


def test_lme_aliases_and_same_content_under_another_id_share_a_group():
    s = _adapter(_row("q1", "first", "identical text", has_answer=True))
    oracle = _adapter(_row("q1", "first", "shorter"), _row("q2", "second", "identical text"))
    rows = _lme({"longmemeval_s": s, "longmemeval_oracle": oracle}, "test")
    assert {row.group for row in rows} == {"q1"}
    assert {row.split for row in rows} == {"diagnostic"}
    assert rows[0].support_ids == (rows[0].units[0].id,)
    assert rows[1].support_ids == ()
    assert rows[1].support_session_ids == (rows[1].units[0].session_id,)
    assert rows[0].gold not in rows[0].units[0].text
    assert rows[0].query == "Question q1"


def test_missing_pins_are_counted_and_wrong_bytes_fail_closed(tmp_path):
    data = load_multitask_data(tmp_path)
    assert not data.samples
    assert set(data.inventory) == {
        "locomo",
        "longmemeval_s",
        "longmemeval_oracle",
        "beam_128k",
        "memoryagentbench",
    }
    assert all(item["status"] == "missing" for item in data.inventory.values())
    (tmp_path / "locomo10.json").write_text("[]", encoding="utf-8")
    import pytest

    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        load_multitask_data(tmp_path)


def test_controlled_lme_removes_shared_distractors_without_exposing_source_label_ids():
    rows = []
    for qid in ("a", "b", "c", "d", "e"):
        row = _row(qid, f"answer_{qid}", f"Unique evidence {qid}", has_answer=True)
        row["haystack_session_ids"].append("common-filler")
        row["haystack_dates"].append(row["haystack_dates"][0])
        row["haystack_sessions"].append([{"role": "user", "content": "Shared filler text"}])
        rows.append(row)
    results = _lme({"longmemeval_s": _adapter(*rows)}, "test", controlled=True)
    originals = [row for row in results if row.dataset == "longmemeval_s"]
    controlled = [row for row in results if row.dataset == "longmemeval_s_disjoint"]
    assert len(originals) == len(controlled) == 5
    assert {row.group for row in originals} == {"a"}
    assert {row.split for row in controlled} == {"train", "dev", "sealed"}
    assert all(len(row.units) == 2 for row in originals)
    assert all(len(row.units) == 1 for row in controlled)
    assert all(row.support_ids == (row.units[0].id,) for row in controlled)
    assert all("answer_" not in row.units[0].id for row in controlled)


def test_document_units_reassemble_native_bytes_within_budget():
    from gluomem_bench.optimization.multitask_data import _document_units

    passage = "long paragraph containing Māori words 😀. " * 11 + "🌳" * 30
    units = _document_units(passage, "history", max_bytes=41)
    assert "".join(unit.text for unit in units) == passage
    assert all(0 < len(unit.text.encode("utf-8")) <= 41 for unit in units)
    assert len({unit.id for unit in units}) == len(units)


def test_native_lme_abstention_keeps_its_original_subtype_and_gold():
    rows = _lme({"longmemeval_s": _adapter(_row("original_abs", "session", "Prior text"))}, "test")
    (row,) = rows
    assert row.task == "abstention"
    assert row.native_task == "knowledge-update"
    assert row.gold == "This grading text does not enter the index"


def test_annotation_independent_sampling_can_select_an_unlabelled_row(tmp_path, monkeypatch):
    from gluomem_bench.optimization import multitask_data as module

    (tmp_path / "locomo10.json").touch()
    monkeypatch.setattr(
        module, "LoCoMoAdapter", lambda *args, **kwargs: SimpleNamespace(excluded_counts=dict)
    )
    ids = sorted(("a", "b"), key=lambda qid: module._digest(f"test:single-hop:{qid}"))
    rows = [
        module.MemorySample(
            "locomo",
            "single-hop",
            qid,
            "conv-47",
            "dev",
            "question",
            (),
            ("unit",) if index else (),
        )
        for index, qid in enumerate(ids)
    ]
    monkeypatch.setattr(module, "_locomo", lambda adapter, seed: rows)

    preferred = load_multitask_data(tmp_path, per_task=1, seed="test")
    unbiased = load_multitask_data(tmp_path, per_task=1, seed="test", prefer_support=False)

    assert preferred.samples == (rows[1],)
    assert unbiased.samples == (rows[0],)
    assert unbiased.inventory["locomo"]["prefer_support"] is False
