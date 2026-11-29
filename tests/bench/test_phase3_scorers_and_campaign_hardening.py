"""Phase 3A tests: BEAM scorers, LongMemEval retrieval attribution, MAB hash-seed
determinism, binary-search evidence budgeting, RackClient retries, and paired reporting."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.store import FrameStore
from gluomem.storage.db import MindDB

import gluomem_bench.bench.rack as rack_mod
from gluomem_bench.bench.beam_scoring import _result as beam_scoring_result
from gluomem_bench.bench.beam_suite import (
    KNOWN_BEAM_REFERENCE_ANOMALIES,
    BeamSuiteAdapter,
    score_event_ordering,
    score_event_ordering_calibrated,
    score_question_aware_rubric,
    segment_ordered_items,
)
from gluomem_bench.bench.mab_campaign import EVIDENCE_TOKEN_BUDGET, _reader_evidence
from gluomem_bench.bench.mab_suite import (
    _deterministic_list,
    _deterministic_min,
    _DeterministicSet,
)
from gluomem_bench.bench.metrics import retrieval_scores
from gluomem_bench.bench.rack import FatalRackError, RackClient, RackProfile
from gluomem_bench.bench.report import build_paired_comparison
from gluomem_bench.bench.retriever import GluoMemRetriever
from gluomem_bench.bench.suite_campaign import run_history, verify_history
from gluomem_bench.bench.types import Prediction, RetrievedDoc, Sample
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
    assert _deterministic_list({"zeta", "alpha", "mid"}) == ["alpha", "mid", "zeta"]
    assert _deterministic_min({"zeta", "alpha", "mid"}, key=len) == "mid"

    # Exercise MABScorer.upstream across multiple PYTHONHASHSEED processes with
    # both set(...) calls and set comprehensions that tie on edit distance.
    script = """
import json
import sys
import types
from gluomem_bench.bench.mab_suite import MABScorer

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
def post_process(pred, answers, meta):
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
    }
'''

class _FakeSuite:
    def _source_bytes(self, relative):
        if relative == "entity2id.json":
            return json.dumps(entity2id).encode("utf-8")
        if relative == "upstream/utils/eval_other_utils.py":
            return upstream_code.encode("utf-8")
        raise ValueError(relative)

scorer = MABScorer(_FakeSuite())
metrics, details = scorer.upstream["post_process"](
    {"output": "zat"}, ["bat"], {"sub_dataset": "recsys_redial_full"}
)
print(json.dumps({"metrics": metrics, "details": details}, sort_keys=True))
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
    assert outputs[0]["details"]["best1"] == "bat"
    assert outputs[0]["details"]["best2"] == "bat"
    assert outputs[0]["details"]["iter1"] == sorted(outputs[0]["details"]["iter1"])
    assert outputs[0]["details"]["iter2"] == sorted(outputs[0]["details"]["iter2"])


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
    per_line = (EVIDENCE_TOKEN_BUDGET - base_overhead) // max(cutoff_lines, 1)
    if cutoff_lines == 0:
        per_line = EVIDENCE_TOKEN_BUDGET + 50
    else:
        # Ensure cutoff_lines fits (<= 4096) and cutoff_lines + 1 overflows (> 4096).
        per_line = (EVIDENCE_TOKEN_BUDGET - base_overhead) // cutoff_lines
        while base_overhead + (cutoff_lines + 1) * per_line <= EVIDENCE_TOKEN_BUDGET:
            base_overhead += 1

    calls: list[str] = []

    class _CountingClient:
        def prompt_token_count(self, messages: list[dict[str, str]]) -> int:
            ev = json.loads(messages[-1]["content"])["evidence"]
            calls.append(ev)
            return base_overhead + per_line * len(ev.splitlines())

    kept, receipt = _reader_evidence(
        _CountingClient(),
        "question?",
        original,
        system_prompt="sys",
        system="gluomem",
    )
    expected_kept = "".join(lines[:cutoff_lines])
    expected_tokens = base_overhead + per_line * cutoff_lines
    assert kept == expected_kept
    assert receipt["kept_text"] == expected_kept
    assert receipt["kept_tokens"] == expected_tokens
    assert receipt["kept_lines"] == cutoff_lines
    assert len(calls) <= math.ceil(math.log2(total_lines)) + 2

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
    out = tmp_path / "suite-run"
    result = run_history(
        cfg=cfg,
        adapter=_FakeMabAdapter(),
        samples=[sample],
        profile=profile,
        out=out,
        system="dense",
        transport=httpx.MockTransport(serve),
        evidence_token_budget=budget,
        retriever_factory=lambda c, cv, ans: _FiftyLineRetriever(ans),
    )
    assert result["questions"] == 1
    assert verify_history(out) == result

    ev_rows = json.loads((out / "reader-evidence.json").read_bytes())
    assert len(ev_rows) == 1
    assert ev_rows[0]["kept_text"] == expected_kept
    assert ev_rows[0]["kept_tokens"] == 3900
    assert ev_rows[0]["kept_lines"] == 19

    tok_calls = [
        json.loads(line)
        for line in (out / "evidence-tokenizer.jsonl").read_bytes().splitlines()
        if line
    ]
    assert len(tok_calls) <= math.ceil(math.log2(total_lines)) + 2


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
        assert len(rows) == 1
        assert rows[0]["status"] == 200
        assert rows[0]["retries"] == 2
        assert "response_text" not in rows[0]
    finally:
        client.close()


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
