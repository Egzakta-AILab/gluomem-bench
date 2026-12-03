"""gluomem_bench.bench.retriever — GluoMemRetriever: the system under test.

Wraps ``HybridSearch`` over per-conversation ``.mind`` files
(``<db_dir>/{conv_id}.mind``, produced by ``gluomem bench ingest``): LoCoMo QA
is per-conversation and HybridSearch has no conversation scoping, so one DB
per conversation keeps retrieval uncontaminated and matches the "one user's
memory" semantics of the published numbers.

Context lines are date-prefixed: frames with an explicit ``event_time`` render
``[event_time] content``, while undated frames render
``[observed created_at] content`` so observation timestamps are never presented
as event dates.

Abstention: when the search abstains (or returns nothing) the retriever
answers ``benchmark.answer.abstain_text`` WITHOUT an LLM call; usable LoCoMo
categories carry no abstention gold, so the simple policy is the honest one.
"""

from __future__ import annotations

import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gluomem.embedding.providers import make_embedder
from gluomem.embedding.reranker import make_reranker
from gluomem.frames.provenance import ProvenanceRecord, get_frames_provenance
from gluomem.frames.store import FrameStore
from gluomem.kg.graph import KnowledgeGraph
from gluomem.search.hybrid import HybridSearch
from gluomem.storage.db import MindDB
from gluomem.timeutil import parse_utc

from gluomem_bench.bench.types import Prediction, RetrievedDoc, Sample

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from gluomem.embedding.base import Embedder
    from gluomem.embedding.reranker import Reranker
    from gluomem.frames.store import Frame

    from gluomem_bench.bench.types import AnswerFn
    from gluomem_bench.config import AppConfig

_LONGMEMEVAL_WEEKDAY_RE = re.compile(r"\s*\([A-Za-z]+\)\s*")


def parse_question_date(raw: str | None) -> datetime | None:
    """Parse a sample ``question_date`` into an aware UTC ``datetime``.

    Supports ISO-8601 strings (via ``gluomem.timeutil.parse_utc``) as well as
    LongMemEval ``YYYY/MM/DD (Day) HH:MM`` and ``YYYY/MM/DD`` formats. Returns
    ``None`` when empty or unparseable.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return parse_utc(text)
    except ValueError:
        pass
    cleaned = _LONGMEMEVAL_WEEKDAY_RE.sub(" ", text).strip()
    for fmt in ("%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M", "%Y/%m/%d"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def _is_raw_turn(frame: Frame) -> bool:
    return ":session:" in frame.gop_id and frame.source == "import"


def _dia_id_from_provenance(records: Sequence[ProvenanceRecord], conv_id: str) -> str | None:
    """Deterministically attribute an extracted frame to its turn/session ID.

    Prefers ``message_id`` when present, otherwise extracts the session ID from
    ``source_ref`` (stripping ``"{conv_id}:session:"`` or ``"session:"`` prefix
    when present). Never inspects ``Sample.evidence``.
    """
    for prov in records:
        if prov.message_id is not None:
            mid = prov.message_id.strip()
            if mid:
                return mid
    conv_session_prefix = f"{conv_id}:session:"
    for prov in records:
        ref = prov.source_ref.strip()
        if not ref:
            continue
        if ref.startswith(conv_session_prefix):
            stripped = ref[len(conv_session_prefix) :].strip()
            if stripped:
                return stripped
        if ref.startswith("session:"):
            stripped = ref[len("session:") :].strip()
            if stripped:
                return stripped
        return ref
    return None


class GluoMemRetriever:
    """``Retriever`` protocol impl over per-conversation memory DBs."""

    name = "gluomem"

    def __init__(
        self,
        cfg: AppConfig,
        *,
        db_dir: Path,
        answer_fn: AnswerFn,
        content_to_dias: Mapping[str, tuple[str, ...]],
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        include_sources: bool | None = None,
    ) -> None:
        self._cfg = cfg
        self._db_dir = Path(db_dir)
        self._answer_fn = answer_fn
        self._include_sources = (
            cfg.benchmark.answer.include_sources if include_sources is None else include_sources
        )
        self._content_to_dias = content_to_dias
        self._embedder = embedder
        self._reranker = reranker
        # ``None`` is a legitimate *resolved* reranker (rerank disabled), so a
        # plain None-check can't tell "not yet resolved" from "resolved to off".
        # An injected reranker (e.g. a test stub) is treated as already resolved
        # and wins over config.
        self._reranker_resolved = reranker is not None
        self._stacks: dict[str, HybridSearch] = {}
        # The runner fans answer() out to threads; SQLite access (stack
        # creation + search) is serialized here so only the LLM call overlaps.
        self._lock = threading.Lock()

    def _resolve_embedder(self, db: MindDB) -> Embedder:
        """The query-side embedder MUST match the one that embedded the
        frames at ingest — else vector similarities are noise and hybrid
        search silently degrades to keyword-only. Resolve from config
        (real MiniLM by default), built once and shared across stacks. The
        mock is only built when config names it and allows fakes; each
        store also checks the embedder fingerprint recorded at ingest.
        """
        if self._embedder is None:
            self._embedder = make_embedder(self._cfg)
        return self._embedder

    def _resolve_reranker(self) -> Reranker | None:
        """Resolve the cross-encoder reranker from config, mirroring the
        embedder. ``HybridSearch`` only reranks when ``search.rerank.enabled``
        AND a reranker is present; without this the flag is inert and rerank
        silently no-ops. Built once (the model lazy-loads on first score) and
        shared across every per-conversation stack. ``make_reranker`` returns
        ``None`` when rerank is disabled, so that is a valid terminal state.
        """
        if not self._reranker_resolved:
            self._reranker = make_reranker(self._cfg)
            self._reranker_resolved = True
        return self._reranker

    def _search_for(self, conv_id: str) -> HybridSearch:
        stack = self._stacks.get(conv_id)
        if stack is None:
            db_path = self._db_dir / f"{conv_id}.mind"
            if not db_path.is_file():
                raise FileNotFoundError(
                    f"no memory DB for conversation '{conv_id}' at {db_path} "
                    f"— run `gluomem bench ingest --dataset locomo --db-dir "
                    f"{self._db_dir}` first"
                )
            db = MindDB(db_path, dim=self._cfg.storage.vector_dim)
            embedder = self._resolve_embedder(db)
            store = FrameStore(db, embedder=embedder, chunking=self._cfg.chunking)
            kg = KnowledgeGraph(db)
            stack = HybridSearch(
                db,
                store,
                self._cfg,
                embedder=embedder,
                reranker=self._resolve_reranker(),
                kg=kg,
            )
            self._stacks[conv_id] = stack
        return stack

    def answer(self, s: Sample) -> Prediction:
        start = time.perf_counter()
        query_now = parse_question_date(s.question_date)
        with self._lock:
            stack = self._search_for(s.conv_id)
            result = stack.search(
                s.question,
                limit=self._cfg.benchmark.answer.context_k,
                now=query_now,
                **({"include_sources": True} if self._include_sources else {}),
            )
            prov_by_frame: dict[int, list[ProvenanceRecord]] = {}
            if not result.abstained and result.hits:
                frame_ids = [h.frame.id for h in result.hits]
                for prov in get_frames_provenance(stack._db.backend, frame_ids, scope=stack.scope):
                    prov_by_frame.setdefault(prov.frame_id, []).append(prov)
        decision = result.abstention.as_dict() if result.abstention else None
        if result.abstained or not result.hits:
            return Prediction(
                sample_id=s.id,
                answer=self._cfg.benchmark.answer.abstain_text,
                abstained=True,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                abstention=decision,
            )
        docs: list[RetrievedDoc] = []
        lines: list[str] = []
        for hit in result.hits:
            frame = hit.frame
            # Provenance-first attribution for all frames (raw turns and extracted
            # I/P/B frames); fall back to content lookup only for legacy stores
            # that lack memory_provenance rows.
            dia_id = _dia_id_from_provenance(prov_by_frame.get(frame.id, ()), s.conv_id)
            if dia_id is None and _is_raw_turn(frame):
                dias = self._content_to_dias.get(frame.content)
                if dias:
                    # Deterministic tie-break without consulting gold evidence.
                    dia_id = dias[0]
            docs.append(
                RetrievedDoc(
                    rank=hit.rank,
                    text=frame.content,
                    score=hit.final,
                    dia_id=dia_id,
                    frame_id=frame.id,
                )
            )
            if self._include_sources:
                from gluomem.search.sources import format_source_evidence

                if frame.event_time:
                    lines.append(f"[event time {frame.event_time}] {frame.content}")
                elif not any(source.observed_at for source in hit.sources):
                    lines.append(f"[frame recorded {frame.created_at}] {frame.content}")
                else:
                    lines.append(frame.content)
                for source in hit.sources:
                    lines.append(format_source_evidence(source, event_time=frame.event_time))
            elif frame.event_time:
                lines.append(f"[{frame.event_time}] {frame.content}")
            else:
                lines.append(f"[observed {frame.created_at}] {frame.content}")
        out = self._answer_fn(s.reader_question, "\n".join(lines))
        return Prediction(
            sample_id=s.id,
            answer=out.text,
            retrieved=tuple(docs),
            prompt_tokens=out.prompt_tokens,
            completion_tokens=out.completion_tokens,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            abstention=decision,
        )

    def manifest_extra(self) -> dict[str, Any]:
        """Effective retrieval provenance for the run manifest (the runner wires
        this into ``retriever_info``). Records what ACTUALLY ran, not just what
        config asked for: ``rerank.active`` is whether a reranker was resolved
        (non-None), the guard against a silent regression where config claims
        ``enabled`` but no reranker is wired.
        """
        rerank = self._cfg.search.rerank
        return {
            "embedder": self._cfg.embedding.model,
            "include_sources": self._include_sources,
            "rerank": {
                "enabled": rerank.enabled,
                "model": rerank.model,
                "pool": rerank.pool,
                "active": self._resolve_reranker() is not None,
            },
            "abstain": {
                "enabled": self._cfg.search.abstain.enabled,
                "score": self._cfg.search.abstain.score,
                "threshold": self._cfg.search.abstain.threshold,
                "calibration": self._cfg.search.abstain.calibration or "uncalibrated",
            },
        }


__all__ = ["GluoMemRetriever", "parse_question_date"]
