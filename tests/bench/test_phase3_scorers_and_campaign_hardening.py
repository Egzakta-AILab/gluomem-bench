"""Phase 3A tests: BEAM scorers, LongMemEval retrieval attribution, MAB hash-seed
determinism, binary-search evidence budgeting, RackClient retries, and paired reporting."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import types
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.store import FrameStore
from gluomem.storage.db import MindDB

import gluomem_bench.bench.rack as rack_mod
from gluomem_bench.bench.beam_eval import CALIBRATED_PROTOCOL
from gluomem_bench.bench.beam_scoring import _result as beam_scoring_result
from gluomem_bench.bench.beam_suite import (
    KNOWN_BEAM_REFERENCE_ANOMALIES,
    BeamSuiteAdapter,
    score_event_ordering,
    score_event_ordering_calibrated,
    score_question_aware_rubric,
    segment_ordered_items,
)
from gluomem_bench.bench.mab_campaign import EVIDENCE_TOKEN_BUDGET, _messages, _reader_evidence
from gluomem_bench.bench.mab_suite import MABCase, MABScorer, _DeterministicSet
from gluomem_bench.bench.metrics import retrieval_scores
from gluomem_bench.bench.rack import FatalRackError, RackClient, RackProfile
from gluomem_bench.bench.rack_trace import WorkloadBudget
from gluomem_bench.bench.report import build_paired_comparison
from gluomem_bench.bench.retriever import GluoMemRetriever
from gluomem_bench.bench.suite_campaign import run_history, verify_history
from gluomem_bench.bench.tokenizer_policy import pack_whole_line_prefix
from gluomem_bench.bench.types import Prediction, RetrievedDoc, Sample
from gluomem_bench.cli import main as cli_main
from gluomem_bench.config import AppConfig
from gluomem_bench.ingest import Conversation, Session, Turn
from gluomem_bench.llm.outputs import AnswerResult

SHA = "a" * 64


# ---------------------------------------------------------------------------
# 1. BEAM Event-Ordering Fix (GB-02), Segmentation, Question-Aware Rubric & Anomalies
# ---------------------------------------------------------------------------


def test_segment_ordered_items_handles_single_line_and_multiline_formats() -> None:
    assert segment_ordered_items("1. First item 2. Second item 3. Third item") == [
        "First item",
        "Second item",
        "Third item",
    ]
    assert segment_ordered_items("1) Alpha 2) Beta 3) Gamma") == [
        "Alpha",
        "Beta",
        "Gamma",
    ]
    assert segment_ordered_items("1. First item\n\n2. Second item\n3. Third item") == [
        "First item",
        "Second item",
        "Third item",
    ]
    assert segment_ordered_items("- One\n\n- Two\n* Three\n• Four") == [
        "One",
        "Two",
        "Three",
        "Four",
    ]
    assert segment_ordered_items("- One - Two - Three") == ["One", "Two", "Three"]
    assert segment_ordered_items("• One • Two • Three") == ["One", "Two", "Three"]
    assert segment_ordered_items("1. Bought 2.5L water 2. Ran 5km 3. Slept") == [
        "Bought 2.5L water",
        "Ran 5km",
        "Slept",
    ]
    assert segment_ordered_items("   \n\n  ") == []


def test_event_ordering_calibrated_zeroes_abstention_and_matches_single_vs_multiline() -> None:
    ref3 = ["Booked flight", "Packed luggage", "Boarded plane"]
    ref4 = ["Booked flight", "Packed luggage", "Boarded plane", "Landed in Rome"]
    ref5 = [
        "Booked flight",
        "Packed luggage",
        "Boarded plane",
        "Landed in Rome",
        "Checked into hotel",
    ]

    def eq(reference_item: str, candidate: str) -> bool:
        return reference_item.lower() == candidate.strip().lower()

    # Native scorer preserves tau_norm as report_metric and adds matched_events + final_score.
    native_idk = score_event_ordering(ref3, "I don't know", equivalent=eq)
    assert native_idk["report_metric"] == "tau_norm"
    assert native_idk["matched_events"] == 0
    assert native_idk["tau_norm"] == pytest.approx(0.1464466, abs=1e-4)
    assert native_idk["final_score"] == 0.0

    # Calibrated scorer reports final_score == 0.0 (NOT 0.146 / 0.211) on zero matches.
    for ref in (ref3, ref4):
        cal_idk = score_event_ordering_calibrated(ref, "I don't know", equivalent=eq)
        assert cal_idk["report_metric"] == "final_score"
        assert cal_idk["matched_events"] == 0
        assert cal_idk["final_score"] == 0.0
        assert cal_idk["report_score"] == 0.0

    cal_blank = score_event_ordering_calibrated(ref3, "  \n ", equivalent=eq)
    assert cal_blank["matched_events"] == 0
    assert cal_blank["final_score"] == 0.0
    assert cal_blank["report_score"] == 0.0

    # Single-line vs 5-line formatting gives identical tau_norm and final_score.
    one_line_perfect = (
        "1. Booked flight 2. Packed luggage 3. Boarded plane "
        "4. Landed in Rome 5. Checked into hotel"
    )
    five_line_perfect = "\n".join(f"{i}. {item}" for i, item in enumerate(ref5, 1))
    res_one = score_event_ordering_calibrated(ref5, one_line_perfect, equivalent=eq)
    res_five = score_event_ordering_calibrated(ref5, five_line_perfect, equivalent=eq)
    assert res_one["tau_norm"] == res_five["tau_norm"] == pytest.approx(1.0)
    assert res_one["final_score"] == res_five["final_score"] == pytest.approx(1.0)
    assert res_one["matched_events"] == res_five["matched_events"] == 5

    # Partially swapped order: single-line vs multiline still identical.
    one_line_swapped = (
        "1) Booked flight 2) Boarded plane 3) Packed luggage "
        "4) Landed in Rome 5) Checked into hotel"
    )
    five_line_swapped = (
        "- Booked flight\n- Boarded plane\n- Packed luggage\n- Landed in Rome\n- Checked into hotel"
    )
    swap_one = score_event_ordering_calibrated(ref5, one_line_swapped, equivalent=eq)
    swap_five = score_event_ordering_calibrated(ref5, five_line_swapped, equivalent=eq)
    assert swap_one["tau_norm"] == pytest.approx(swap_five["tau_norm"])
    assert swap_one["final_score"] == pytest.approx(swap_five["final_score"])
    assert swap_one["f1"] == pytest.approx(swap_five["f1"])


def test_question_aware_rubric_passes_probing_question_with_every_nugget() -> None:
    seen: list[tuple[str, str, str]] = []

    def satisfy(question: str, nugget: str, answer: str) -> float:
        seen.append((question, nugget, answer))
        return 1.0 if nugget.lower() in answer.lower() else 0.5

    result = score_question_aware_rubric(
        "When is the kickoff meeting?",
        ["May 20", "2 PM"],
        "The kickoff meeting is on May 20.",
        satisfy=satisfy,
    )
    assert seen == [
        ("When is the kickoff meeting?", "May 20", "The kickoff meeting is on May 20."),
        ("When is the kickoff meeting?", "2 PM", "The kickoff meeting is on May 20."),
    ]
    assert result["probing_question"] == "When is the kickoff meeting?"
    assert result["rubric_compliance"] == pytest.approx(0.75)
    assert result["nuggets"] == 2
    assert result["nugget_scores"] == [1.0, 0.5]

    bool_result = score_question_aware_rubric(
        "Favorite color?",
        ["blue", "not red"],
        "blue",
        satisfy=lambda q, n, a: n == "blue",
    )
    assert bool_result["rubric_compliance"] == pytest.approx(0.5)

    with pytest.raises(RuntimeError):
        score_question_aware_rubric("Q?", ["n"], "A")
    with pytest.raises(ValueError):
        score_question_aware_rubric("Q?", ["n"], "A", satisfy=lambda q, n, a: 0.75)


def test_known_beam_reference_anomalies_attached_on_load_and_beam_scoring_result() -> None:
    assert KNOWN_BEAM_REFERENCE_ANOMALIES["beam-100K-9:qa:11"] == {
        "reason": "plan_vs_realized_chat_mismatch",
        "expected_in_plan": "May 22",
        "realized_in_chat": "May 20, 2024 at 2 PM",
    }
    assert KNOWN_BEAM_REFERENCE_ANOMALIES["beam-100K-13:qa:6"] == {
        "reason": "ambiguous_in_session_update",
        "earlier_state": "7 series / 4,200 pages",
        "updated_state": "8 series / 4,800 pages",
    }

    def _make_row(conv_id: str, probe_count: int) -> dict[str, Any]:
        return {
            "conversation_id": conv_id,
            "chat": [
                [
                    {
                        "id": 0,
                        "role": "user",
                        "time_anchor": "May-20-2024",
                        "content": "Let us meet on May 20, 2024 at 2 PM.",
                    },
                    {"id": 1, "role": "assistant", "content": "Noted."},
                ]
            ],
            "probing_questions": {
                "temporal_reasoning": [
                    {
                        "question": f"Probe {i}?",
                        "ideal_response": f"Answer {i}",
                        "rubric": [f"Nugget {i}"],
                    }
                    for i in range(probe_count)
                ]
            },
        }

    adapter = BeamSuiteAdapter.from_rows("100K", [_make_row("9", 12), _make_row("13", 7)])
    by_id = {s.id: s for s in adapter.load()}
    assert (
        by_id["beam-100K-9:qa:11"].metadata["reference_anomaly"]
        == (KNOWN_BEAM_REFERENCE_ANOMALIES["beam-100K-9:qa:11"])
    )
    assert (
        by_id["beam-100K-13:qa:6"].metadata["reference_anomaly"]
        == (KNOWN_BEAM_REFERENCE_ANOMALIES["beam-100K-13:qa:6"])
    )
    assert by_id["beam-100K-9:qa:0"].metadata == {}

    eo_res = beam_scoring_result(
        {"tau_norm": 0.146, "f1": 0.0, "final_score": 0.0},
        "event_ordering",
    )
    assert eo_res["report_metric"] == "tau_norm"
    assert eo_res["report_score"] == 0.146
    assert eo_res["final_score"] == 0.0
    assert eo_res["f1"] == 0.0

    rubric_res = beam_scoring_result({"llm_judge_score": 1.0}, "preference_following")
    assert rubric_res["report_metric"] == "llm_judge_score"
    assert "final_score" not in rubric_res
    assert "f1" not in rubric_res


# ---------------------------------------------------------------------------
# 2. LongMemEval Retrieval Session/Turn Matching & Provenance Attribution (GB-04)
# ---------------------------------------------------------------------------


def test_retrieval_scores_matches_longmemeval_turn_ids_against_session_gold() -> None:
    sample = Sample(
        id="lme_1",
        conv_id="lme_1",
        question="What book did I finish?",
        gold="Dune",
        category=1,
        category_name="single-session-user",
        evidence=("haystack_sess_3",),
    )
    # Multiple turns from the same gold session must deduplicate to 1 gold match.
    pred = Prediction(
        sample_id="lme_1",
        answer="Dune",
        retrieved=(
            RetrievedDoc(rank=1, text="t0", score=0.9, dia_id="haystack_sess_3:0"),
            RetrievedDoc(rank=2, text="t1", score=0.8, dia_id="haystack_sess_3:2"),
            RetrievedDoc(rank=3, text="t2", score=0.7, dia_id="haystack_sess_1:4"),
            RetrievedDoc(rank=4, text="t3", score=0.6, dia_id="haystack_sess_3:5"),
            RetrievedDoc(rank=5, text="t4", score=0.5, dia_id=None),
        ),
    )
    by_family = {
        sc.tag.metric_family: sc.value
        for sc in retrieval_scores(pred, sample, ks=[1, 5], dataset_sha=SHA)
    }
    assert by_family["precision@1"] == pytest.approx(1.0)
    assert by_family["evidence_recall@1"] == pytest.approx(1.0)
    assert by_family["evidence_hit@1"] == 1.0
    assert by_family["precision@5"] == pytest.approx(0.2)
    assert by_family["evidence_recall@5"] == pytest.approx(1.0)
    assert by_family["evidence_hit@5"] == 1.0

    # Multi-session gold: 2 distinct gold sessions matched by turn IDs.
    multi = Sample(
        id="lme_2",
        conv_id="lme_2",
        question="Compare trips",
        gold="2 trips",
        category=4,
        category_name="multi-session",
        evidence=("haystack_sess_1", "haystack_sess_3"),
    )
    by_family_multi = {
        sc.tag.metric_family: sc.value
        for sc in retrieval_scores(pred, multi, ks=[5], dataset_sha=SHA)
    }
    assert by_family_multi["precision@5"] == pytest.approx(0.4)
    assert by_family_multi["evidence_recall@5"] == pytest.approx(1.0)
    assert by_family_multi["evidence_hit@5"] == 1.0

    # Mixed session + turn gold never exceeds precision@k <= 1.0.
    mixed = Sample(
        id="lme_3",
        conv_id="lme_3",
        question="Q",
        gold="A",
        category=1,
        category_name="single-session-user",
        evidence=("haystack_sess_3", "haystack_sess_3:0"),
    )
    by_family_mixed = {
        sc.tag.metric_family: sc.value
        for sc in retrieval_scores(pred, mixed, ks=[1], dataset_sha=SHA)
    }
    assert by_family_mixed["precision@1"] <= 1.0
    assert by_family_mixed["evidence_recall@1"] <= 1.0


def test_gluomem_retriever_attributes_extracted_frames_from_provenance_without_reading_evidence(
    bench_cfg: Any, tmp_path: Path, answer_fn: Any
) -> None:
    conv_id = "lme-prov-1"
    cfg = bench_cfg.with_overrides({"search.abstain.enabled": False})
    embedder = MockEmbedder(dim=cfg.storage.vector_dim)
    db = MindDB(tmp_path / f"{conv_id}.mind", dim=cfg.storage.vector_dim)
    try:
        store = FrameStore(db, embedder=embedder, chunking=cfg.chunking)
        f1 = store.create_i_frame(
            f"{conv_id}:facts",
            "User finished reading Dune Messiah in Kyoto.",
            source="user_stated",
            event_time="2024-03-10T10:00:00",
        )
        f2 = store.create_i_frame(
            f"{conv_id}:facts",
            "User prefers Kyoto green tea every morning.",
            source="user_stated",
            event_time="2024-03-11T10:00:00",
        )
        f3 = store.create_i_frame(
            f"{conv_id}:facts",
            "User booked a Kyoto train pass.",
            source="user_stated",
            event_time="2024-03-12T10:00:00",
        )
        scope = store.scope
        with db.transaction():
            db.backend.execute(
                "INSERT INTO memory_provenance (tenant_id, principal_id, namespace, "
                "frame_id, source_event_id, source_type, source_ref, message_id, "
                "verbatim_span, created_at) VALUES (?, ?, ?, ?, NULL, 'chat_turn', ?, ?, ?, ?)",
                (
                    *scope.as_tuple(),
                    f1.id,
                    "session:haystack_sess_3",
                    "haystack_sess_3:2",
                    "Dune Messiah",
                    "2024-03-10T10:00:00",
                ),
            )
            db.backend.execute(
                "INSERT INTO memory_provenance (tenant_id, principal_id, namespace, "
                "frame_id, source_event_id, source_type, source_ref, message_id, "
                "verbatim_span, created_at) VALUES (?, ?, ?, ?, NULL, 'chat_turn', ?, NULL, ?, ?)",
                (
                    *scope.as_tuple(),
                    f2.id,
                    "session:haystack_sess_7",
                    "green tea",
                    "2024-03-11T10:00:00",
                ),
            )
            db.backend.execute(
                "INSERT INTO memory_provenance (tenant_id, principal_id, namespace, "
                "frame_id, source_event_id, source_type, source_ref, message_id, "
                "verbatim_span, created_at) VALUES (?, ?, ?, ?, NULL, 'chat_turn', ?, NULL, ?, ?)",
                (
                    *scope.as_tuple(),
                    f3.id,
                    f"{conv_id}:session:haystack_sess_9",
                    "train pass",
                    "2024-03-12T10:00:00",
                ),
            )
    finally:
        db.close()

    retriever = GluoMemRetriever(
        cfg,
        db_dir=tmp_path,
        answer_fn=answer_fn,
        content_to_dias={},
        embedder=embedder,
    )

    class _GuardedSample:
        id = "lme-prov-1:qa:0"
        conv_id = "lme-prov-1"
        question = "Kyoto Dune Messiah green tea train pass"
        reader_question = "Kyoto Dune Messiah green tea train pass"
        question_date = "2024-03-15T10:00:00Z"

        @property
        def evidence(self) -> tuple[str, ...]:
            raise AssertionError("GluoMemRetriever must never inspect Sample.evidence")

    pred = retriever.answer(_GuardedSample())  # type: ignore[arg-type]
    dia_by_frame = {d.frame_id: d.dia_id for d in pred.retrieved}
    assert dia_by_frame[f1.id] == "haystack_sess_3:2"
    assert dia_by_frame[f2.id] == "haystack_sess_7"
    assert dia_by_frame[f3.id] == "haystack_sess_9"

    # Verify end-to-end retrieval_scores hits on LongMemEval session-level gold!
    sample = Sample(
        id=f"{conv_id}:qa:0",
        conv_id=conv_id,
        question="Kyoto Dune Messiah",
        gold="Dune Messiah",
        category=1,
        category_name="single-session-user",
        evidence=("haystack_sess_3", "haystack_sess_7", "haystack_sess_9"),
    )
    by_family = {
        sc.tag.metric_family: sc.value
        for sc in retrieval_scores(pred, sample, ks=[5], dataset_sha=SHA)
    }
    assert by_family["evidence_hit@5"] == 1.0
    assert by_family["evidence_recall@5"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Deterministic PYTHONHASHSEED-Independent recsys_redial_full Scoring
# ---------------------------------------------------------------------------


def test_mab_scorer_recsys_is_deterministic_across_pythonhashseeds(tmp_path: Path) -> None:
    assert list(_DeterministicSet(["zeta", "alpha", "mid"])) == ["alpha", "mid", "zeta"]
    assert min(_DeterministicSet(["zeta", "alpha", "mid"]), key=len) == "mid"

    # Exercise MABScorer.upstream across multiple PYTHONHASHSEED processes with
    # both set(...) calls and set comprehensions in ReDial, while verifying
    # built-in list/set/isinstance remain completely intact for eventqa_full
    # and factconsolidation.
    script = """
import json
import sys
import types
from gluomem_bench.bench.mab_suite import MABCase, MABScorer
from gluomem_bench.bench.types import Sample

# Stub optional scorer dependencies cleanly if absent in test venv.
if "editdistance" not in sys.modules:
    ed = types.ModuleType("editdistance")
    def _ed(a, b):
        if len(a) != len(b):
            return abs(len(a) - len(b)) + sum(x != y for x, y in zip(a, b))
        return sum(x != y for x, y in zip(a, b))
    ed.eval = _ed
    sys.modules["editdistance"] = ed
if "rouge_score" not in sys.modules:
    rs_pkg = types.ModuleType("rouge_score")
    rs_mod = types.ModuleType("rouge_score.rouge_scorer")
    class _RS:
        def __init__(self, *a, **k): pass
    rs_mod.RougeScorer = _RS
    rs_pkg.rouge_scorer = rs_mod
    sys.modules["rouge_score"] = rs_pkg
    sys.modules["rouge_score.rouge_scorer"] = rs_mod
if "numpy" not in sys.modules:
    sys.modules["numpy"] = types.ModuleType("numpy")

entity2id = {"cat": 1, "bat": 2, "hat": 3, "mat": 4, "rat": 5, "sat": 6, "pat": 7}
upstream_code = '''
def eval_recsys_redial(pred, answers):
    with open("./processed_data/Recsys_Redial/entity2id.json", "r") as f:
        e2i = json.load(f)
    # Tie-breaking over BOTH set(...) and a set comprehension {k for k in ...}
    s1 = set(e2i.keys())
    best1 = min(s1, key=lambda x: edit_distance(pred["output"], x))
    s2 = {k for k in e2i.keys()}
    best2 = None
    best_d = 999
    for cand in s2:
        d = edit_distance(pred["output"], cand)
        if d < best_d:
            best_d = d
            best2 = cand
    return {"recsys_recall@5": 1.0 if best1 in answers else 0.0}, {
        "best1": best1,
        "best2": best2,
        "iter1": list(s1),
        "iter2": [x for x in s2],
        "is_set": isinstance(s1, set),
        "is_list": isinstance(answers, list),
    }

def eval_eventqa(pred, answers):
    # Upstream eventqa_full calls isinstance(..., list) which broke when list
    # was shadowed with a function in the shared namespace.
    assert isinstance(answers, list)
    matched = any(a.lower() in pred["output"].lower() for a in answers if isinstance(a, str))
    return (
        {"substring_exact_match": 1.0 if matched else 0.0},
        {"is_list": isinstance(answers, list)},
    )

def eval_factconsolidation(pred, answers):
    assert isinstance(answers, list)
    matched = any(a.lower() in pred["output"].lower() for a in answers)
    return {"substring_exact_match": 1.0 if matched else 0.0}, {"count": len(answers)}

def post_process(pred, answers, meta):
    sub = meta["sub_dataset"]
    if "recsys" in sub:
        return eval_recsys_redial(pred, answers)
    if "eventqa" in sub:
        return eval_eventqa(pred, answers)
    return eval_factconsolidation(pred, answers)
'''

class _FakeSuite:
    def _source_bytes(self, relative):
        if relative == "entity2id.json":
            return json.dumps(entity2id).encode("utf-8")
        if relative == "upstream/utils/eval_other_utils.py":
            return upstream_code.encode("utf-8")
        raise ValueError(relative)

scorer = MABScorer(_FakeSuite())
redial_case = MABCase(
    sample=Sample("h:qa:0", "h", "rec?", '["bat"]', 1, "recsys_redial_full"),
    family="Test_Time_Learning",
    source="recsys_redial_full",
    row_index=0,
    question_index=0,
    source_id="q0",
    answers=("bat",),
    metadata={},
)
eventqa_case = MABCase(
    sample=Sample("h:qa:1", "h", "ev?", '["opened door", "unlocked gate"]', 1, "eventqa_full"),
    family="Accurate_Retrieval",
    source="eventqa_full",
    row_index=0,
    question_index=1,
    source_id="q1",
    answers=("opened door", "unlocked gate"),
    metadata={},
)
fc_case = MABCase(
    sample=Sample("h:qa:2", "h", "fc?", '["Seattle"]', 1, "factconsolidation_sh_6k"),
    family="Conflict_Resolution",
    source="factconsolidation_sh_6k",
    row_index=0,
    question_index=2,
    source_id="q2",
    answers=("Seattle",),
    metadata={},
)
r_score = scorer.score(redial_case, "zat")
e_score = scorer.score(eventqa_case, "Then she opened door quickly.")
f_score = scorer.score(fc_case, "Moved to Seattle in 2024.")
print(json.dumps({
    "redial": {"value": r_score.value, "details": r_score.details},
    "eventqa": {"value": e_score.value, "details": e_score.details},
    "factconsolidation": {"value": f_score.value, "details": f_score.details},
    "list_shadowed": "list" in scorer.upstream,
    "set_shadowed": "set" in scorer.upstream,
}, sort_keys=True))
"""
    outputs = []
    for seed in ("1", "42", "1337", "999999"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        outputs.append(json.loads(proc.stdout.strip()))
    assert all(out == outputs[0] for out in outputs[1:])
    first = outputs[0]
    assert first["list_shadowed"] is False
    assert first["set_shadowed"] is False
    assert first["redial"]["value"] == 1.0
    assert first["redial"]["details"]["best1"] == "bat"
    assert first["redial"]["details"]["best2"] == "bat"
    assert first["redial"]["details"]["is_set"] is True
    assert first["redial"]["details"]["is_list"] is True
    assert first["redial"]["details"]["iter1"] == sorted(first["redial"]["details"]["iter1"])
    assert first["redial"]["details"]["iter2"] == sorted(first["redial"]["details"]["iter2"])
    assert first["eventqa"]["value"] == 1.0
    assert first["eventqa"]["details"]["is_list"] is True
    assert first["factconsolidation"]["value"] == 1.0


def test_mab_scorer_does_not_shadow_list_on_eventqa_full_inline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct in-process regression test for eventqa_full isinstance(..., list)."""
    for mod_name in ("numpy", "editdistance", "rouge_score", "rouge_score.rouge_scorer"):
        if mod_name not in sys.modules:
            stub = types.ModuleType(mod_name)
            if mod_name == "editdistance":
                stub.eval = lambda a, b: 0 if a == b else 1  # type: ignore[attr-defined]
            if mod_name == "rouge_score.rouge_scorer":
                stub.RougeScorer = lambda *a, **k: object()  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, mod_name, stub)
    if not hasattr(sys.modules["rouge_score"], "rouge_scorer"):
        monkeypatch.setattr(
            sys.modules["rouge_score"],
            "rouge_scorer",
            sys.modules["rouge_score.rouge_scorer"],
            raising=False,
        )

    upstream_code = """
def post_process(output, answers, meta):
    if not isinstance(answers, list):
        raise AssertionError("answers must be list")
    text = output["output"].lower()
    hit = 1.0 if any(a.lower() in text for a in answers) else 0.0
    return {"substring_exact_match": hit}, {"sub_dataset": meta["sub_dataset"]}
"""

    class _Suite:
        def _source_bytes(self, relative: str) -> bytes:
            if relative == "upstream/utils/eval_other_utils.py":
                return upstream_code.encode("utf-8")
            raise ValueError(relative)

    scorer = MABScorer(_Suite())
    assert "list" not in scorer.upstream
    assert "set" not in scorer.upstream
    for src, ans, pred in (
        ("eventqa_full", ("event A", "event B"), "The answer is event B."),
        ("factconsolidation_sh_6k", ("Berlin",), "Updated capital: Berlin."),
    ):
        case = MABCase(
            sample=Sample(f"h:{src}", "h", "q?", json.dumps(list(ans)), 1, src),
            family="Accurate_Retrieval" if src == "eventqa_full" else "Conflict_Resolution",
            source=src,
            row_index=0,
            question_index=0,
            source_id=src,
            answers=ans,
            metadata={},
        )
        scored = scorer.score(case, pred)
        assert scored.value == 1.0
        assert scored.metric == "substring_exact_match"


# ---------------------------------------------------------------------------
# 4. Exact Binary Search for Evidence Token Budget (suite_campaign & mab_campaign)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cutoff_lines", [0, 1, 13, 25, 49])
def test_mab_reader_evidence_binary_search_matches_linear_with_logarithmic_calls(
    cutoff_lines: int,
) -> None:
    total_lines = 50
    lines = [f"line-{i:02d}: payload data\n" for i in range(total_lines)]
    original = "".join(lines)
    base_overhead = 100
    if cutoff_lines == 0:
        per_line = EVIDENCE_TOKEN_BUDGET + 50
    else:
        # Ensure cutoff_lines fits (<= 4096) and cutoff_lines + 1 overflows (> 4096).
        per_line = (EVIDENCE_TOKEN_BUDGET - base_overhead) // cutoff_lines
        while base_overhead + (cutoff_lines + 1) * per_line <= EVIDENCE_TOKEN_BUDGET:
            base_overhead += 1

    bsearch_calls: list[str] = []
    linear_calls: list[str] = []

    class _CountingClient:
        def __init__(self, sink: list[str]) -> None:
            self._sink = sink

        def prompt_token_count(self, messages: list[dict[str, str]]) -> int:
            ev = json.loads(messages[-1]["content"])["evidence"]
            self._sink.append(ev)
            return base_overhead + per_line * len(ev.splitlines())

    kept_lin, receipt_lin = _reader_evidence(
        _CountingClient(linear_calls),
        "question?",
        original,
        system_prompt="sys",
        system="gluomem",
    )
    kept_bin, receipt_bin = _reader_evidence(
        _CountingClient(bsearch_calls),
        "question?",
        original,
        system_prompt="sys",
        system="gluomem",
        packing_mode="whole-line-bsearch-v2",
    )
    expected_kept = "".join(lines[:cutoff_lines])
    expected_tokens = base_overhead + per_line * cutoff_lines
    assert kept_lin == kept_bin == expected_kept
    assert receipt_lin["kept_tokens"] == receipt_bin["kept_tokens"] == expected_tokens
    assert receipt_lin["kept_lines"] == receipt_bin["kept_lines"] == cutoff_lines
    assert "packing_protocol" not in receipt_lin
    assert receipt_bin["packing_protocol"] == "whole-line-bsearch-v2"
    assert len(bsearch_calls) <= math.ceil(math.log2(total_lines)) + 2

    # Shared helper direct check matches both modes.
    direct_kept, direct_orig, direct_toks = pack_whole_line_prefix(
        original,
        budget=EVIDENCE_TOKEN_BUDGET,
        count_fn=lambda ev: base_overhead + per_line * len(ev.splitlines()),
        mode="whole-line-bsearch-v2",
    )
    assert direct_kept == expected_kept
    assert direct_orig == base_overhead + per_line * total_lines
    assert direct_toks == expected_tokens

    # Verify overhead > budget raises exact FatalRackError.
    class _HugeOverheadClient:
        def prompt_token_count(self, messages: list[dict[str, str]]) -> int:
            return EVIDENCE_TOKEN_BUDGET + 1

    with pytest.raises(FatalRackError, match="overhead"):
        _reader_evidence(
            _HugeOverheadClient(),
            "question?",
            original,
            system_prompt="sys",
            system="gluomem",
            packing_mode="whole-line-bsearch-v2",
        )


def test_legacy_linear_scan_receipt_replays_with_zero_unrecorded_probes() -> None:
    """Synthetic archived linear-scan receipt must replay cleanly without midpoint probes."""
    lines = [f"entry-{i:02d}: legacy record\n" for i in range(50)]
    original = "".join(lines)
    question = "What happened?"
    system_prompt = "sys"
    # Base=100, 300/line => 13 lines = 4000 <= 4096, 14 lines = 4300 > 4096.
    recorded: dict[str, int] = {}

    def record_probe(text: str) -> None:
        key = json.dumps(_messages(question, text, system_prompt=system_prompt), sort_keys=True)
        recorded[key] = 100 + 300 * len(text.splitlines())

    # Exact legacy linear-scan probe set ONLY: full original, "", then 1..14 lines.
    record_probe(original)
    record_probe("")
    for n in range(1, 15):
        record_probe("".join(lines[:n]))

    unrecorded_probes: list[str] = []

    class _StrictLegacyReplayTokenizer:
        def prompt_token_count(self, messages: list[dict[str, str]]) -> int:
            key = json.dumps(messages, sort_keys=True)
            if key not in recorded:
                unrecorded_probes.append(json.loads(messages[-1]["content"])["evidence"])
                raise ValueError("served evidence tokenizer receipt missing or inconsistent")
            return recorded[key]

    kept, receipt = _reader_evidence(
        _StrictLegacyReplayTokenizer(),
        question,
        original,
        system_prompt=system_prompt,
        system="gluomem",
    )
    assert unrecorded_probes == []
    assert kept == "".join(lines[:13])
    assert receipt["kept_tokens"] == 4000
    assert receipt["kept_lines"] == 13
    assert "packing_protocol" not in receipt

    # Explicitly selecting bsearch-v2 against a legacy linear-only receipt probes
    # the unrecorded midpoint (line 25) and fails closed, proving the version split.
    with pytest.raises(ValueError, match="receipt missing"):
        _reader_evidence(
            _StrictLegacyReplayTokenizer(),
            question,
            original,
            system_prompt=system_prompt,
            system="gluomem",
            packing_mode="whole-line-bsearch-v2",
        )


def test_suite_campaign_binary_search_reduces_tokenize_calls_and_verifies_offline(
    tmp_path: Path,
) -> None:
    total_lines = 50
    budget = 4096
    lines = [f"fact-{i:02d}: important memory detail\n" for i in range(total_lines)]
    full_context = "".join(lines)
    # 100 base + 200 per line => 19 lines = 3900 <= 4096, 20 lines = 4100 > 4096.
    expected_kept = "".join(lines[:19])

    sample = Sample(
        id="mab-h1:qa:0",
        conv_id="mab-h1",
        question="What is fact-00?",
        gold=json.dumps(["important memory detail"]),
        category=1,
        category_name="factconsolidation_sh_6k",
    )
    conv = Conversation(
        conv_id="mab-h1",
        speakers=("document", "document"),
        sessions=[
            Session(
                index=1,
                date_time=datetime(1970, 1, 1),
                turns=[Turn(speaker="document", text=full_context, dia_id="mab-h1:chunk:0")],
            )
        ],
    )

    class _FakeMabAdapter:
        name = "memoryagentbench_conflict"
        sha = SHA

        def verify(self) -> None:
            return None

        def load(self) -> list[Sample]:
            return [sample]

        def conversations(self) -> list[Conversation]:
            return [conv]

    class _FiftyLineRetriever:
        name = "dense"

        def __init__(self, answer_fn: Any) -> None:
            self._answer_fn = answer_fn

        def answer(self, s: Sample) -> Prediction:
            out: AnswerResult = self._answer_fn(s.reader_question, full_context)
            return Prediction(
                sample_id=s.id,
                answer=out.text,
                prompt_tokens=out.prompt_tokens,
                completion_tokens=out.completion_tokens,
            )

    def serve(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": "example/model", "max_model_len": 131072}]}
            )
        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            ev = json.loads(body["messages"][-1]["content"])["evidence"]
            return httpx.Response(200, json={"count": 100 + 200 * len(ev.splitlines())})
        ev = json.loads(body["messages"][-1]["content"])["evidence"]
        toks = 100 + 200 * len(ev.splitlines())
        return httpx.Response(
            200,
            json={
                "model": "example/model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "important memory detail"},
                    }
                ],
                "usage": {"prompt_tokens": toks, "completion_tokens": 5},
            },
        )

    profile = RackProfile(
        base_url="http://localhost:8000/v1",
        model="example/model",
        max_input_chars=200000,
    )
    cfg = AppConfig(dspy={"model": "mock"})
    out_v2 = tmp_path / "suite-run-v2"
    result_v2 = run_history(
        cfg=cfg,
        adapter=_FakeMabAdapter(),
        samples=[sample],
        profile=profile,
        out=out_v2,
        system="dense",
        transport=httpx.MockTransport(serve),
        evidence_token_budget=budget,
        evidence_packing_mode="whole-line-bsearch-v2",
        retriever_factory=lambda c, cv, ans: _FiftyLineRetriever(ans),
    )
    assert result_v2["questions"] == 1
    assert verify_history(out_v2) == result_v2

    protocol_v2 = json.loads((out_v2 / "protocol.json").read_bytes())
    assert protocol_v2["evidence_packing_protocol"] == "whole-line-bsearch-v2"

    ev_rows_v2 = json.loads((out_v2 / "reader-evidence.json").read_bytes())
    assert len(ev_rows_v2) == 1
    assert ev_rows_v2[0]["kept_text"] == expected_kept
    assert ev_rows_v2[0]["kept_tokens"] == 3900
    assert ev_rows_v2[0]["kept_lines"] == 19
    assert ev_rows_v2[0]["packing_protocol"] == "whole-line-bsearch-v2"

    tok_calls_v2 = [
        json.loads(line)
        for line in (out_v2 / "evidence-tokenizer.jsonl").read_bytes().splitlines()
        if line
    ]
    assert len(tok_calls_v2) <= math.ceil(math.log2(total_lines)) + 2

    # Default linear-v1 produces identical kept_text and kept_tokens.
    out_v1 = tmp_path / "suite-run-v1"
    result_v1 = run_history(
        cfg=cfg,
        adapter=_FakeMabAdapter(),
        samples=[sample],
        profile=profile,
        out=out_v1,
        system="dense",
        transport=httpx.MockTransport(serve),
        evidence_token_budget=budget,
        retriever_factory=lambda c, cv, ans: _FiftyLineRetriever(ans),
    )
    assert verify_history(out_v1) == result_v1
    ev_rows_v1 = json.loads((out_v1 / "reader-evidence.json").read_bytes())
    assert ev_rows_v1[0]["kept_text"] == expected_kept
    assert ev_rows_v1[0]["kept_tokens"] == 3900
    protocol_v1 = json.loads((out_v1 / "protocol.json").read_bytes())
    assert protocol_v1["evidence_packing_protocol"] == "whole-line-linear-v1"


# ---------------------------------------------------------------------------
# 5. Bounded Opt-In Transient Transport Retries in RackClient (rack.py)
# ---------------------------------------------------------------------------


def test_rack_profile_retry_validation_and_zero_retry_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default_profile = RackProfile(base_url="http://localhost:8000/v1", model="example/model")
    assert default_profile.transient_retries == 0
    assert default_profile.retry_backoff_seconds == 0.5

    with pytest.raises(ValueError):
        RackProfile.model_validate(
            {
                "base_url": "http://localhost:8000/v1",
                "model": "example/model",
                "transient_retries": -1,
            }
        )
    with pytest.raises(ValueError):
        RackProfile.model_validate(
            {
                "base_url": "http://localhost:8000/v1",
                "model": "example/model",
                "transient_retries": 6,
            }
        )
    with pytest.raises(ValueError):
        RackProfile.model_validate(
            {
                "base_url": "http://localhost:8000/v1",
                "model": "example/model",
                "retry_backoff_seconds": -0.1,
            }
        )

    sleeps: list[float] = []
    monkeypatch.setattr(rack_mod.time, "sleep", sleeps.append)
    attempts = 0

    def fail_503(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="overloaded")

    client = RackClient(
        default_profile,
        receipt=tmp_path / "calls.jsonl",
        transport=httpx.MockTransport(fail_503),
    )
    try:
        with pytest.raises(httpx.HTTPStatusError):
            client.preflight()
        assert attempts == 1
        assert sleeps == []
        with pytest.raises(FatalRackError):
            client.check()
    finally:
        client.close()


@pytest.mark.parametrize(
    "transient_kind",
    ["timeout", "connect", "remote_protocol", "http_429", "http_502", "http_503", "http_504"],
)
def test_rack_client_opt_in_transient_retries_succeed_with_exponential_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transient_kind: str
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(rack_mod.time, "sleep", sleeps.append)
    attempts = 0

    def serve(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            if transient_kind == "timeout":
                raise httpx.ReadTimeout("timed out")
            if transient_kind == "connect":
                raise httpx.ConnectError("refused")
            if transient_kind == "remote_protocol":
                raise httpx.RemoteProtocolError("peer closed")
            status = int(transient_kind.split("_")[1])
            return httpx.Response(status, text="transient")
        return httpx.Response(200, json={"data": [{"id": "example/model"}]})

    profile = RackProfile(
        base_url="http://localhost:8000/v1",
        model="example/model",
        transient_retries=2,
        retry_backoff_seconds=0.25,
    )
    client = RackClient(
        profile,
        receipt=tmp_path / "calls.jsonl",
        transport=httpx.MockTransport(serve),
    )
    try:
        response = client.preflight()
        assert response == {"data": [{"id": "example/model"}]}
        assert attempts == 3
        assert sleeps == [0.25, 0.5]
        client.check()  # Must not be latched after successful retry!
        rows = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_bytes().splitlines()]
        assert len(rows) == 3
        assert rows[0]["attempt"] == 0 and "error" in rows[0]
        assert rows[1]["attempt"] == 1 and rows[1]["retries"] == 1 and "error" in rows[1]
        assert rows[2]["attempt"] == 2 and rows[2]["retries"] == 2
        assert rows[2]["status"] == 200
        assert "response_text" not in rows[2]
    finally:
        client.close()


def test_rack_client_retry_charges_and_records_every_physical_generation_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mocked 503 -> 200 must charge budget and write receipts for every physical attempt."""
    monkeypatch.setattr(rack_mod.time, "sleep", lambda _d: None)

    def make_server(dispatches: list[str]):
        chat_attempt = 0

        def serve(request: httpx.Request) -> httpx.Response:
            nonlocal chat_attempt
            dispatches.append(request.url.path)
            if request.url.path == "/tokenize":
                return httpx.Response(200, json={"count": 20})
            chat_attempt += 1
            if chat_attempt == 1:
                return httpx.Response(503, text="service overloaded")
            return httpx.Response(
                200,
                json={
                    "model": "example/model",
                    "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 2},
                },
            )

        return serve

    # Case A: max_generation_calls=1 with transient_retries=1 -> attempt 0 consumes
    # the sole call, fails 503, records 1 failed 503 receipt, and attempt 1 is
    # blocked BEFORE dispatching HTTP.
    dispatches_cap1: list[str] = []
    budget_cap1 = WorkloadBudget(max_calls=1)
    profile_cap1 = RackProfile(
        base_url="http://localhost:8000/v1",
        model="example/model",
        max_generation_calls=1,
        transient_retries=1,
        retry_backoff_seconds=0.0,
    )
    client_cap1 = RackClient(
        profile_cap1,
        receipt=tmp_path / "cap1.jsonl",
        budget=budget_cap1,
        transport=httpx.MockTransport(make_server(dispatches_cap1)),
    )
    try:
        with pytest.raises(RuntimeError, match="workload|budget"):
            client_cap1.generate_messages("answer", [{"role": "user", "content": "hi"}])
        assert dispatches_cap1.count("/v1/chat/completions") == 1
        assert budget_cap1.calls == 1
        chat_rows_cap1 = [
            json.loads(line)
            for line in (tmp_path / "cap1.jsonl").read_bytes().splitlines()
            if json.loads(line)["url"].endswith("/chat/completions")
        ]
        assert len(chat_rows_cap1) == 1
        assert chat_rows_cap1[0]["status"] == 503
        assert chat_rows_cap1[0]["attempt"] == 0
        assert "error" in chat_rows_cap1[0]
    finally:
        client_cap1.close()

    # Case B: max_generation_calls=2 with transient_retries=1 -> dispatches 2 HTTP
    # requests (503 then 200), charges budget.calls == 2, and writes 2 receipt rows.
    dispatches_cap2: list[str] = []
    budget_cap2 = WorkloadBudget(max_calls=2)
    profile_cap2 = RackProfile(
        base_url="http://localhost:8000/v1",
        model="example/model",
        max_generation_calls=2,
        transient_retries=1,
        retry_backoff_seconds=0.0,
    )
    client_cap2 = RackClient(
        profile_cap2,
        receipt=tmp_path / "cap2.jsonl",
        budget=budget_cap2,
        transport=httpx.MockTransport(make_server(dispatches_cap2)),
    )
    try:
        result = client_cap2.generate_messages("answer", [{"role": "user", "content": "hi"}])
        assert result["text"] == "ok"
        assert dispatches_cap2.count("/v1/chat/completions") == 2
        assert budget_cap2.calls == 2
        chat_rows_cap2 = [
            json.loads(line)
            for line in (tmp_path / "cap2.jsonl").read_bytes().splitlines()
            if json.loads(line)["url"].endswith("/chat/completions")
        ]
        assert len(chat_rows_cap2) == 2
        assert chat_rows_cap2[0]["status"] == 503 and chat_rows_cap2[0]["attempt"] == 0
        assert chat_rows_cap2[1]["status"] == 200 and chat_rows_cap2[1]["attempt"] == 1
    finally:
        client_cap2.close()


def test_rack_client_does_not_retry_non_transient_status_and_latches_when_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(rack_mod.time, "sleep", sleeps.append)

    # Non-transient HTTP 400 fails immediately without sleeping or retrying.
    attempts_400 = 0

    def serve_400(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_400
        attempts_400 += 1
        return httpx.Response(400, text="bad request")

    profile = RackProfile(
        base_url="http://localhost:8000/v1",
        model="example/model",
        transient_retries=3,
        retry_backoff_seconds=0.5,
    )
    c_400 = RackClient(
        profile, receipt=tmp_path / "c400.jsonl", transport=httpx.MockTransport(serve_400)
    )
    try:
        with pytest.raises(httpx.HTTPStatusError):
            c_400.preflight()
        assert attempts_400 == 1
        assert sleeps == []
        with pytest.raises(FatalRackError):
            c_400.check()
    finally:
        c_400.close()

    # Exhausting transient retries latches failure after 1 + transient_retries attempts.
    attempts_503 = 0

    def serve_503(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_503
        attempts_503 += 1
        return httpx.Response(503, text="still down")

    c_503 = RackClient(
        RackProfile(
            base_url="http://localhost:8000/v1",
            model="example/model",
            transient_retries=2,
            retry_backoff_seconds=0.1,
        ),
        receipt=tmp_path / "c503.jsonl",
        transport=httpx.MockTransport(serve_503),
    )
    try:
        with pytest.raises(httpx.HTTPStatusError):
            c_503.preflight()
        assert attempts_503 == 3
        assert sleeps == [0.1, 0.2]
        with pytest.raises(FatalRackError):
            c_503.check()
    finally:
        c_503.close()


# ---------------------------------------------------------------------------
# 6. Intersection-Paired Denominator & Lifecycle Cost Reporting (report.py)
# ---------------------------------------------------------------------------


def test_build_paired_comparison_handles_uneven_coverage_and_lifecycle_costs() -> None:
    total = [f"s{i}" for i in range(10)]
    # Uneven denominators: gluomem=9, mem0=8, bm25=6; common intersection = s0..s5 (6 samples).
    scores = {
        "gluomem": {
            "s0": 1.0,
            "s1": 1.0,
            "s2": 1.0,
            "s3": 0.0,
            "s4": 1.0,
            "s5": 0.0,
            "s6": 0.0,
            "s7": 0.0,
            "s8": 0.0,
        },
        "mem0": {
            "s0": 1.0,
            "s1": 0.0,
            "s2": 1.0,
            "s3": 1.0,
            "s4": 0.0,
            "s5": 0.0,
            "s6": 1.0,
            "s7": 1.0,
        },
        "bm25": {
            "s0": 0.0,
            "s1": 0.0,
            "s2": 1.0,
            "s3": 0.0,
            "s4": 0.0,
            "s5": 0.0,
        },
    }
    predictions = {
        "gluomem": [
            Prediction(
                sample_id=sid,
                answer="a",
                prompt_tokens=100,
                completion_tokens=20,
                latency_ms=50.0,
            )
            for sid in scores["gluomem"]
        ],
        "mem0": [
            Prediction(
                sample_id=sid,
                answer="a",
                prompt_tokens=150,
                completion_tokens=25,
                latency_ms=80.0,
            )
            for sid in scores["mem0"]
        ],
        "bm25": [
            Prediction(
                sample_id=sid,
                answer="a",
                prompt_tokens=300,
                completion_tokens=10,
                latency_ms=30.0,
            )
            for sid in scores["bm25"]
        ],
    }
    ingest = {
        "gluomem": {"ingest_tokens": 10_000, "ingest_latency_ms": 2_500.0},
        "mem0": {"ingest_tokens": 25_000, "ingest_latency_ms": 6_000.0},
        "bm25": {"ingest_tokens": 0, "ingest_latency_ms": 15.0},
    }

    report = build_paired_comparison(predictions, scores, total_samples=total, ingest_stats=ingest)
    assert report["total_n"] == 10
    assert report["common_n"] == 6
    assert report["common_sample_ids"] == ["s0", "s1", "s2", "s3", "s4", "s5"]

    # Coverage & unpaired vs paired means expose denominator distortion!
    g = report["systems"]["gluomem"]
    m = report["systems"]["mem0"]
    b = report["systems"]["bm25"]
    assert g["coverage"] == pytest.approx(0.9)
    assert m["coverage"] == pytest.approx(0.8)
    assert b["coverage"] == pytest.approx(0.6)
    # Unpaired: mem0 (5/8=0.625) looks ahead of gluomem (4/9=0.444),
    # while on the common 6-sample intersection gluomem (4/6=0.667) beats mem0 (3/6=0.5)!
    assert g["unpaired_mean"] == pytest.approx(4 / 9)
    assert m["unpaired_mean"] == pytest.approx(5 / 8)
    assert g["paired_mean"] == pytest.approx(4 / 6)
    assert m["paired_mean"] == pytest.approx(3 / 6)
    assert b["paired_mean"] == pytest.approx(1 / 6)

    # Pairwise wins / losses / ties on common intersection:
    # gluomem vs mem0 on s0..s5:
    # s0: tie (1,1), s1: g>m, s2: tie (1,1), s3: g<m, s4: g>m, s5: tie (0,0)
    gm = report["pairwise"]["gluomem_vs_mem0"]
    assert gm["paired_n"] == 6
    assert (gm["wins"], gm["losses"], gm["ties"]) == (2, 1, 3)
    assert gm["wins"] + gm["losses"] + gm["ties"] == 6
    assert gm["delta"] == pytest.approx((4 / 6) - (3 / 6))

    # Lifecycle costs: ingest + reader prompt + reader completion; ingest + reader latency.
    assert g["lifecycle_cost"] == {
        "ingest_tokens": 10_000.0,
        "reader_prompt_tokens": 900,
        "reader_completion_tokens": 180,
        "total_tokens": 11_080.0,
        "ingest_latency_ms": 2_500.0,
        "reader_latency_ms": 450.0,
        "total_latency_ms": 2_950.0,
    }
    assert b["lifecycle_cost"]["total_tokens"] == 1_860.0
    assert b["lifecycle_cost"]["total_latency_ms"] == 195.0


# ---------------------------------------------------------------------------
# 7. Versioned CLI Modes: beam --scoring-mode calibrated_v1 & bench compare
# ---------------------------------------------------------------------------


def test_beam_cli_calibrated_scoring_mode_run_and_rescore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        {
            "conversation_id": "1",
            "chat": [
                [
                    {
                        "id": 0,
                        "role": "user",
                        "time_anchor": "March-15-2024",
                        "content": (
                            "First I booked the flight, then I packed my bag. I prefer blue."
                        ),
                    },
                    {"id": 1, "role": "assistant", "content": "Noted."},
                ]
            ],
            "probing_questions": json.dumps(
                {
                    "event_ordering": [
                        {
                            "question": "Order the travel steps.",
                            "ideal_response": "1. Booked flight 2. Packed bag",
                            "rubric": ["Booked flight", "Packed bag"],
                        }
                    ],
                    "preference_following": [
                        {
                            "question": "Which color do I prefer?",
                            "ideal_response": "blue",
                            "rubric": ["Mentions blue"],
                        }
                    ],
                }
            ),
        }
    ]
    data_path = tmp_path / "beam.json"
    data_path.write_text(json.dumps(rows), encoding="utf-8")
    data_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()

    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        RackProfile(
            base_url="http://localhost:8000/v1", model="example/served-model"
        ).model_dump_json(),
        encoding="utf-8",
    )

    seen_rubric_inputs: list[dict[str, Any]] = []

    def serve(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": 20})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "example/served-model"}]})
        body = json.loads(request.content)
        task = body["response_format"]["json_schema"]["name"]
        payload = json.loads(body["messages"][-1]["content"])
        if task == "answer":
            if "Order the travel steps" in payload["question"]:
                content = {"answer": "1. Booked flight 2. Packed bag"}
            else:
                content = {"answer": "You prefer blue."}
        elif "reference_event" in payload:
            eq = int(payload["reference_event"].lower() == payload["candidate_event"].lower())
            content = {"equivalent": eq, "reason": "exact match" if eq else "mismatch"}
        else:
            seen_rubric_inputs.append(payload)
            content = {"score": 1, "reason": "mentions blue"}
        return httpx.Response(
            200,
            json={
                "model": "example/served-model",
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    real_init = RackClient.__init__

    def patched_init(self: RackClient, profile: RackProfile, **kwargs: Any) -> None:
        kwargs["transport"] = httpx.MockTransport(serve)
        real_init(self, profile, **kwargs)

    monkeypatch.setattr(RackClient, "__init__", patched_init)

    out_dir = tmp_path / "beam-calibrated-run"
    rc = cli_main(
        [
            "beam",
            "run",
            "--data",
            str(data_path),
            "--sha256",
            data_sha,
            "--out",
            str(out_dir),
            "--profile",
            str(profile_path),
            "--retriever",
            "bm25",
            "--limit",
            "2",
            "--scoring-mode",
            "calibrated_v1",
        ]
    )
    assert rc == 0
    scores = json.loads(capsys.readouterr().out)
    assert scores["protocol"] == CALIBRATED_PROTOCOL
    assert scores["scoring_mode"] == "calibrated_v1"
    assert scores["by_category"]["event_ordering"]["mean"] == pytest.approx(1.0)
    assert scores["by_category"]["preference_following"]["mean"] == pytest.approx(1.0)
    assert seen_rubric_inputs[0]["probing_question"] == "Which color do I prefer?"

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["protocol"] == CALIBRATED_PROTOCOL
    assert manifest["scoring_mode"] == "calibrated_v1"

    # Offline rescore --check succeeds under calibrated_v1 and rejects adapted_v1 mismatch.
    assert (
        cli_main(
            [
                "beam",
                "rescore",
                str(out_dir),
                "--check",
                "--scoring-mode",
                "calibrated_v1",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        cli_main(
            [
                "beam",
                "rescore",
                str(out_dir),
                "--check",
                "--scoring-mode",
                "adapted_v1",
            ]
        )
        == 1
    )
    assert "mismatch" in capsys.readouterr().err


def test_bench_compare_cli_outputs_paired_comparison_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_a = tmp_path / "run_gluomem"
    run_b = tmp_path / "run_bm25"
    run_a.mkdir()
    run_b.mkdir()

    # Run A covers s1, s2, s3; Run B covers s1, s2 (uneven denominator!).
    (run_a / "manifest.json").write_text(
        json.dumps(
            {
                "retriever": "gluomem",
                "sample_ids": ["s1", "s2", "s3"],
                "dataset_sha": SHA,
                "judge": {"family": "single", "backbones": ["fake"]},
                "usage": {"ingest_tokens": 500, "ingest_latency_ms": 120.0},
            }
        ),
        encoding="utf-8",
    )
    (run_a / "predictions.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_id": sid,
                    "answer": "ans",
                    "retrieved": [],
                    "abstained": False,
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "latency_ms": 20.0,
                }
            )
            for sid in ("s1", "s2", "s3")
        )
        + "\n",
        encoding="utf-8",
    )
    (run_a / "judgments.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_id": sid,
                    "backbone": "fake",
                    "model_slug": "fake",
                    "correct": ok,
                    "score": 1.0 if ok else 0.0,
                    "rationale": "ok",
                    "question": "q",
                    "gold": "g",
                    "prediction": "ans",
                }
            )
            for sid, ok in (("s1", True), ("s2", True), ("s3", False))
        )
        + "\n",
        encoding="utf-8",
    )

    (run_b / "manifest.json").write_text(
        json.dumps(
            {
                "retriever": "bm25",
                "sample_ids": ["s1", "s2"],
                "dataset_sha": SHA,
                "judge": {"family": "single", "backbones": ["fake"]},
            }
        ),
        encoding="utf-8",
    )
    (run_b / "predictions.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_id": sid,
                    "answer": "ans",
                    "retrieved": [],
                    "abstained": False,
                    "prompt_tokens": 80,
                    "completion_tokens": 5,
                    "latency_ms": 15.0,
                }
            )
            for sid in ("s1", "s2")
        )
        + "\n",
        encoding="utf-8",
    )
    (run_b / "judgments.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_id": sid,
                    "backbone": "fake",
                    "model_slug": "fake",
                    "correct": ok,
                    "score": 1.0 if ok else 0.0,
                    "rationale": "ok",
                    "question": "q",
                    "gold": "g",
                    "prediction": "ans",
                }
            )
            for sid, ok in (("s1", True), ("s2", False))
        )
        + "\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "paired.json"
    rc = cli_main(["bench", "compare", str(run_a), str(run_b), "--out", str(out_json)])
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert file_payload["total_n"] == 3
    assert file_payload["common_n"] == 2
    assert file_payload["common_sample_ids"] == ["s1", "s2"]
    assert file_payload["systems"]["gluomem"]["paired_mean"] == pytest.approx(1.0)
    assert file_payload["systems"]["bm25"]["paired_mean"] == pytest.approx(0.5)
    assert file_payload["systems"]["gluomem"]["lifecycle_cost"]["ingest_tokens"] == 500.0
    assert file_payload["pairwise"]["bm25_vs_gluomem"]["losses"] == 1
    assert file_payload["pairwise"]["bm25_vs_gluomem"]["ties"] == 1

    # Comparing fewer than 2 run dirs fails cleanly.
    assert cli_main(["bench", "compare", str(run_a)]) == 1
    assert "at least two" in capsys.readouterr().err
