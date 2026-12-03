"""Unit tests for GluoMemRetriever logical clock, evidence isolation, timestamp
grounding, and REFINE consolidation scoring."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.store import FrameStore
from gluomem.kg.graph import KnowledgeGraph
from gluomem.llm.fake import NullExtractors
from gluomem.search.hybrid import HybridSearch
from gluomem.storage.db import MindDB
from gluomem.write.events import _canonical_event_payload
from gluomem.write.gate import make_scanner

import gluomem_bench.bench.retriever as retriever_mod
from gluomem_bench.bench.beam_ingest import _events as beam_events
from gluomem_bench.bench.retriever import GluoMemRetriever, parse_question_date
from gluomem_bench.bench.runner import ingest_per_conversation
from gluomem_bench.bench.types import Sample
from gluomem_bench.ingest import Conversation, Session, Turn, ingest_conversation
from gluomem_bench.llm.extraction_eval import score_consolidation_case
from gluomem_bench.llm.outputs import StoredCandidate


def _build_db(
    db_dir: Path,
    conv_id: str,
    cfg: Any,
    embedder: MockEmbedder,
    frames: list[dict[str, Any]],
) -> None:
    db_dir.mkdir(parents=True, exist_ok=True)
    db = MindDB(db_dir / f"{conv_id}.mind", dim=cfg.storage.vector_dim)
    try:
        store = FrameStore(db, embedder=embedder, chunking=cfg.chunking)
        for spec in frames:
            store.create_i_frame(
                spec["gop"],
                spec["content"],
                source=spec.get("source", "user_stated"),
                event_time=spec.get("event_time"),
                created_at=spec.get("created_at"),
            )
    finally:
        db.close()


def test_parse_question_date_formats() -> None:
    assert parse_question_date("2023/05/20 (Sat) 14:30") == datetime(
        2023, 5, 20, 14, 30, tzinfo=UTC
    )
    assert parse_question_date("2023/05/20 (Sat)") == datetime(2023, 5, 20, 0, 0, tzinfo=UTC)
    assert parse_question_date("2023-05-20T14:30:00Z") == datetime(2023, 5, 20, 14, 30, tzinfo=UTC)
    assert parse_question_date("2023-05-20T14:30:00") == datetime(2023, 5, 20, 14, 30, tzinfo=UTC)
    assert parse_question_date(None) is None
    assert parse_question_date("") is None
    assert parse_question_date("not-a-date") is None


def test_named_humans_reach_extraction_with_identity_and_observation_time() -> None:
    from gluomem.write.events import _format_event_source

    session = Session(
        index=1,
        date_time=datetime(2025, 6, 13, 12),
        turns=[
            Turn("Dana", "My new job starts next month.", "a"),
            Turn("Tess", "Mine starts in winter.", "b"),
        ],
    )
    (event,) = beam_events(Conversation("work", ("Dana", "Tess"), [session]))
    assert [m.role for m in event.messages] == ["user", "user"]
    assert [m.participant_id for m in event.messages] == ["Dana", "Tess"]
    source, _, _ = _format_event_source(event)
    assert 'participant="Dana"' in source and 'participant="Tess"' in source
    assert 'observed_at="2025-06-13T12:00:00"' in source
    assert "[a] user: My new job starts next month." in source


def test_retriever_binds_hybrid_search_clock_to_question_date(
    bench_cfg: Any, tmp_path: Path, answer_fn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    conv_id = "conv-clock-1"
    cfg = bench_cfg.with_overrides(
        {
            "search.abstain.enabled": False,
            "search.decay_halflife_days": 30.0,
        }
    )
    embedder = MockEmbedder(dim=cfg.storage.vector_dim)
    _build_db(
        tmp_path,
        conv_id,
        cfg,
        embedder,
        [
            {
                "gop": f"{conv_id}:facts",
                "content": "Alice adopted a stray greyhound in Portland.",
                "created_at": "2023-05-19T14:30:00",
                "event_time": "2023-05-19T14:30:00",
            }
        ],
    )

    observed_nows: list[datetime | str | None] = []
    real_search = HybridSearch.search

    def spy_search(self: HybridSearch, *args: Any, **kwargs: Any) -> Any:
        observed_nows.append(kwargs.get("now"))
        return real_search(self, *args, **kwargs)

    monkeypatch.setattr(HybridSearch, "search", spy_search)

    retriever = GluoMemRetriever(
        cfg,
        db_dir=tmp_path,
        answer_fn=answer_fn,
        content_to_dias={},
        embedder=embedder,
    )

    lme_sample = Sample(
        id=f"{conv_id}:qa:0",
        conv_id=conv_id,
        question="What dog did Alice adopt in Portland?",
        gold="greyhound",
        category=5,
        category_name="temporal-reasoning",
        question_date="2023/05/20 (Sat) 14:30",
    )
    iso_sample = Sample(
        id=f"{conv_id}:qa:1",
        conv_id=conv_id,
        question="What dog did Alice adopt in Portland?",
        gold="greyhound",
        category=5,
        category_name="temporal-reasoning",
        question_date="2023-05-20T14:30:00Z",
    )
    wall_sample = Sample(
        id=f"{conv_id}:qa:2",
        conv_id=conv_id,
        question="What dog did Alice adopt in Portland?",
        gold="greyhound",
        category=5,
        category_name="temporal-reasoning",
        question_date=None,
    )

    p_lme = retriever.answer(lme_sample)
    p_iso = retriever.answer(iso_sample)
    p_wall = retriever.answer(wall_sample)

    expected_2023 = datetime(2023, 5, 20, 14, 30, tzinfo=UTC)
    assert observed_nows == [expected_2023, expected_2023, None]

    # Scores at the same logical 2023 timestamp match identically, and are
    # higher than decaying a 2023 frame against execution wall-clock time.
    assert p_lme.retrieved and p_iso.retrieved and p_wall.retrieved
    assert p_lme.retrieved[0].score == pytest.approx(p_iso.retrieved[0].score)
    assert p_lme.retrieved[0].score > p_wall.retrieved[0].score

    # Query time is passed directly via HybridSearch.search(..., now=...) without
    # mutable clock state on the retriever.
    assert not hasattr(retriever, "_query_now")
    assert not hasattr(retriever, "_logical_clock")
    assert retriever_mod.parse_question_date is parse_question_date


def test_provenance_first_attribution_and_historical_created_at_decay(
    bench_cfg: Any, tmp_path: Path, answer_fn: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    conv_id = "conv-dup-turn"
    duplicate_text = "Confirmed: deploy on Friday."
    conv = Conversation(
        conv_id=conv_id,
        speakers=("User", "Assistant"),
        sessions=[
            Session(
                index=1,
                date_time=datetime(2023, 1, 1, 10, 0, 0),
                turns=[Turn(speaker="User", text=duplicate_text, dia_id="s1:0")],
            ),
            Session(
                index=2,
                date_time=datetime(2023, 5, 15, 10, 0, 0),
                turns=[Turn(speaker="User", text=duplicate_text, dia_id="s2:0")],
            ),
        ],
    )

    # Verify beam_ingest._events populates historical created_at without changing
    # _canonical_event_payload hashes.
    events = beam_events(conv)
    assert [e.created_at for e in events] == [
        "2023-01-01T10:00:00",
        "2023-05-15T10:00:00",
    ]
    for ev in events:
        without_created = ev.model_copy(update={"created_at": None})
        assert _canonical_event_payload(ev) == _canonical_event_payload(without_created)

    # Ingest via ingest_per_conversation with default backdate_created_at=False
    # to verify runner enables historical backdating automatically.
    cfg = bench_cfg.with_overrides(
        {
            "search.abstain.enabled": False,
            "search.decay_halflife_days": 30.0,
            "write.backdate_created_at": False,
            "write.extraction_backend": "none",
            "write.raw_turns.enabled": True,
        }
    )
    assert cfg.write.backdate_created_at is False
    embedder = MockEmbedder(dim=cfg.storage.vector_dim)

    class _FakeAdapter:
        def verify(self) -> None:
            return None

        def conversations(self) -> list[Conversation]:
            return [conv]

    monkeypatch.setattr("gluomem_bench.bench.runner.make_adapter", lambda _d, _c: _FakeAdapter())
    db_dir = tmp_path / "stores"
    reports = ingest_per_conversation(
        cfg,
        dataset="locomo",
        db_dir=db_dir,
        facade=NullExtractors(),
        embedder=embedder,
    )
    assert len(reports) == 1

    # Confirm both turns persisted their historical created_at timestamps.
    db = MindDB(db_dir / f"{conv_id}.mind", dim=cfg.storage.vector_dim)
    try:
        rows = db.fetchall("SELECT gop_id, created_at FROM memory_frames ORDER BY gop_id")
        assert [(r["gop_id"], r["created_at"]) for r in rows] == [
            (f"{conv_id}:session:1", "2023-01-01T10:00:00"),
            (f"{conv_id}:session:2", "2023-05-15T10:00:00"),
        ]
    finally:
        db.close()

    # Even when content_to_dias lists s1:0 first, historical recency decay ranks
    # the 2023-05-15 turn #1 at question_date="2023-05-16" AND provenance-first
    # attribution credits "s2:0" (NOT "s1:0").
    retriever = GluoMemRetriever(
        cfg,
        db_dir=db_dir,
        answer_fn=answer_fn,
        content_to_dias={f"User: {duplicate_text}": ("s1:0", "s2:0")},
        embedder=embedder,
    )
    pred = retriever.answer(
        Sample(
            id=f"{conv_id}:qa:0",
            conv_id=conv_id,
            question="Confirmed deploy on Friday",
            gold="Friday",
            category=1,
            category_name="single-session-user",
            evidence=("s2:0",),
            question_date="2023-05-16T10:00:00Z",
        )
    )
    assert len(pred.retrieved) == 2
    assert pred.retrieved[0].dia_id == "s2:0"
    assert pred.retrieved[1].dia_id == "s1:0"
    assert pred.retrieved[0].score > pred.retrieved[1].score

    # Also verify direct ingest_conversation with backdate_created_at=True works identically.
    direct_dir = tmp_path / "direct"
    direct_dir.mkdir()
    direct_db = MindDB(direct_dir / f"{conv_id}.mind", dim=cfg.storage.vector_dim)
    try:
        backdated_cfg = cfg.with_overrides({"write.backdate_created_at": True})
        ingest_conversation(
            conv,
            facade=NullExtractors(),
            scanner=make_scanner(backdated_cfg),
            store=FrameStore(direct_db, embedder=embedder, chunking=backdated_cfg.chunking),
            kg=KnowledgeGraph(direct_db),
            cfg=backdated_cfg,
        )
    finally:
        direct_db.close()
    direct_retriever = GluoMemRetriever(
        cfg,
        db_dir=direct_dir,
        answer_fn=answer_fn,
        content_to_dias={f"User: {duplicate_text}": ("s1:0", "s2:0")},
        embedder=embedder,
    )
    direct_pred = direct_retriever.answer(
        Sample(
            id=f"{conv_id}:qa:1",
            conv_id=conv_id,
            question="Confirmed deploy on Friday",
            gold="Friday",
            category=1,
            category_name="single-session-user",
            evidence=("s2:0",),
            question_date="2023-05-16T10:00:00Z",
        )
    )
    assert direct_pred.retrieved[0].dia_id == "s2:0"


def test_retriever_never_reads_sample_evidence(
    bench_cfg: Any, tmp_path: Path, answer_fn: Any
) -> None:
    conv_id = "conv-ev-1"
    cfg = bench_cfg.with_overrides({"search.abstain.enabled": False})
    embedder = MockEmbedder(dim=cfg.storage.vector_dim)
    turn_text = "Bob: I adopted a cat yesterday."
    _build_db(
        tmp_path,
        conv_id,
        cfg,
        embedder,
        [
            {
                "gop": f"{conv_id}:session:1",
                "content": turn_text,
                "source": "import",
                "created_at": "2023-05-08T10:00:00",
                "event_time": "2023-05-08T10:00:00",
            }
        ],
    )

    retriever = GluoMemRetriever(
        cfg,
        db_dir=tmp_path,
        answer_fn=answer_fn,
        content_to_dias={turn_text: ("D1:3", "D2:3")},
        embedder=embedder,
    )

    p_none = retriever.answer(
        Sample(
            id=f"{conv_id}:qa:0",
            conv_id=conv_id,
            question="adopted a cat yesterday",
            gold="cat",
            category=4,
            category_name="single-hop",
            evidence=(),
        )
    )
    p_second = retriever.answer(
        Sample(
            id=f"{conv_id}:qa:1",
            conv_id=conv_id,
            question="adopted a cat yesterday",
            gold="cat",
            category=4,
            category_name="single-hop",
            evidence=("D2:3",),
        )
    )
    assert p_none.retrieved[0].dia_id == "D1:3"
    assert p_second.retrieved[0].dia_id == "D1:3"

    class _NoEvidenceSample:
        def __init__(self, sample_conv_id: str) -> None:
            self.id = f"{sample_conv_id}:qa:2"
            self.conv_id = sample_conv_id
            self.question = "adopted a cat yesterday"
            self.reader_question = "adopted a cat yesterday"
            self.question_date = "2023-05-09T10:00:00Z"

        @property
        def evidence(self) -> tuple[str, ...]:
            raise AssertionError("GluoMemRetriever must never inspect Sample.evidence")

    p_guarded = retriever.answer(_NoEvidenceSample(conv_id))  # type: ignore[arg-type]
    assert p_guarded.retrieved[0].dia_id == "D1:3"


@pytest.mark.parametrize("include_sources", [False, True])
def test_retriever_renders_observed_distinctly_from_explicit_event_time(
    bench_cfg: Any, tmp_path: Path, answer_fn: Any, include_sources: bool
) -> None:
    conv_id = "conv-ts-1"
    cfg = bench_cfg.with_overrides(
        {"search.abstain.enabled": False, "benchmark.answer.include_sources": include_sources}
    )
    embedder = MockEmbedder(dim=cfg.storage.vector_dim)
    dated_text = "User attended the marathon race in Boston."
    undated_text = "User prefers marathon training in the morning."
    _build_db(
        tmp_path,
        conv_id,
        cfg,
        embedder,
        [
            {
                "gop": f"{conv_id}:facts",
                "content": dated_text,
                "created_at": "2023-12-10T10:00:00",
                "event_time": "2023-11-24T00:00:00",
            },
            {
                "gop": f"{conv_id}:facts",
                "content": undated_text,
                "created_at": "2023-12-10T10:00:00",
                "event_time": None,
            },
        ],
    )

    retriever = GluoMemRetriever(
        cfg,
        db_dir=tmp_path,
        answer_fn=answer_fn,
        content_to_dias={},
        embedder=embedder,
    )
    p = retriever.answer(
        Sample(
            id=f"{conv_id}:qa:0",
            conv_id=conv_id,
            question="marathon Boston morning training",
            gold="Boston",
            category=5,
            category_name="temporal-reasoning",
            question_date="2023-12-11T10:00:00Z",
        )
    )
    assert not p.abstained
    ((_, context),) = answer_fn.calls
    lines = context.splitlines()
    event_label = "event time " if include_sources else ""
    record_label = "frame recorded" if include_sources else "observed"
    assert f"[{event_label}2023-11-24T00:00:00] {dated_text}" in lines
    assert f"[{record_label} 2023-12-10T10:00:00] {undated_text}" in lines
    assert f"[2023-12-10T10:00:00] {undated_text}" not in lines


def test_score_consolidation_case_supports_refine_action() -> None:
    candidates = [
        StoredCandidate(frame_id=10, content="User owns a road bike.", kind="fact"),
        StoredCandidate(frame_id=11, content="User lives in Denver.", kind="fact"),
    ]
    case = {
        "case_id": "cons-refine-1",
        "split": "train",
        "new_claim": "User owns a carbon-frame Trek Domane road bike.",
        "candidates": candidates,
        "decision": {"action": "REFINE", "target_frame_id": 10},
    }

    exact = score_consolidation_case(
        case,
        {
            "action": "REFINE",
            "target_frame_id": 10,
            "rationale": "Adds bike brand and frame detail without contradicting prior fact.",
        },
    )
    assert exact.score == 1.0
    assert exact.errors == {}

    wrong_target = score_consolidation_case(
        case,
        {"action": "REFINE", "target_frame_id": 11},
    )
    assert wrong_target.score == 0.5
    assert wrong_target.errors == {"wrong_target": 1}

    invalid_target = score_consolidation_case(
        case,
        {"action": "REFINE", "target_frame_id": 999},
    )
    assert invalid_target.score == 0.5
    assert "invalid_target" in invalid_target.errors

    missing_target = score_consolidation_case(
        case,
        {"action": "REFINE", "target_frame_id": None},
    )
    assert missing_target.score == 0.5
    assert "invalid_target" in missing_target.errors
    assert "wrong_target" in missing_target.errors

    wrong_action = score_consolidation_case(
        case,
        {"action": "SUPERSEDE", "target_frame_id": 10},
    )
    assert wrong_action.score == 0.0
    assert "wrong_action" in wrong_action.errors
