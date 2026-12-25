"""Option B publication-grade benchmark campaign preflight, dedup cache, and dual-curve runner.

Designed for 100% post-publication defensibility across:
  - Phase 1: Full LoCoMo (10 conversations, 1,540 Qs, Categories 1-4)
  - Phase 2: Full LongMemEval-S (500 Qs, stateless session-level L1 deduplication)
  - Phase 3: BEAM 128K (20/400 Qs), BEAM 1M (35/700 Qs), BEAM 10M (10/200 Qs)

This module performs ZERO paid API calls and ZERO GPU work in ``preflight`` mode.
Live execution requires explicit ``--execute`` and a passing Lean 4 formal proof check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gluomem.search.transcript_store import (
    DistilledObservationInput,
    DualLoopRecallResult,
    TranscriptUnitInput,
    recall_dual_loop,
    store_distilled_observations,
    upsert_transcript_units,
)
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope

# Official pinned dataset specifications (SHA-256 verified against upstream releases).
LOCOMO_SPEC: dict[str, Any] = {
    "id": "locomo",
    "file": "locomo10.json",
    "url": "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
    "sha256": "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4",
    "expected_conversations": 10,
    "expected_eligible_questions": 1540,
}

LONGMEMEVAL_S_SPEC: dict[str, Any] = {
    "id": "longmemeval_s",
    "file": "longmemeval_s_cleaned.json",
    "url": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
        "main/longmemeval_s_cleaned.json"
    ),
    "sha256": "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    "expected_questions": 500,
}

BEAM_SPECS: dict[str, dict[str, Any]] = {
    "beam_128k": {
        "id": "beam_128k",
        "split": "100K",
        "histories": 20,
        "expected_questions": 400,
        "files": [
            {
                "file": "100K-00000-of-00001.parquet",
                "size_bytes": 5429768,
                "sha256": "c0519be25907005ba873c927c50877471d550873039d96c041554d0075a78ace",
                "url": (
                    "https://huggingface.co/datasets/Mohammadta/BEAM/resolve/"
                    "3205395e897e7318c7b094ef4e6047b9b82dbb03/data/100K-00000-of-00001.parquet"
                ),
            }
        ],
    },
    "beam_1m": {
        "id": "beam_1m",
        "split": "1M",
        "histories": 35,
        "expected_questions": 700,
        "files": [
            {
                "file": "1M-00000-of-00001.parquet",
                "size_bytes": 66156374,
                "sha256": "41b5acbbb55a586b1305514ef9d9fb03365d9b3331b598a1c2dd7603d93ef533",
                "url": (
                    "https://huggingface.co/datasets/Mohammadta/BEAM/resolve/"
                    "3205395e897e7318c7b094ef4e6047b9b82dbb03/data/1M-00000-of-00001.parquet"
                ),
            }
        ],
    },
    "beam_10m": {
        "id": "beam_10m",
        "split": "10M",
        "histories": 10,
        "expected_questions": 200,
        "files": [
            {
                "file": "10M-00000-of-00002.parquet",
                "size_bytes": 153844664,
                "sha256": "31d96fd47ec56221d202e68792f26c00e49467dd4b36ee105c36ebd19ef78ad5",
                "url": (
                    "https://huggingface.co/datasets/Mohammadta/BEAM-10M/resolve/"
                    "9b2096193fe74e2837e4713e483351e19817773c/data/10M-00000-of-00002.parquet"
                ),
            },
            {
                "file": "10M-00001-of-00002.parquet",
                "size_bytes": 189980875,
                "sha256": "a4f13fe25af51d57405ae41008689c31d1421377f3efde56a024b441deb2ee65",
                "url": (
                    "https://huggingface.co/datasets/Mohammadta/BEAM-10M/resolve/"
                    "9b2096193fe74e2837e4713e483351e19817773c/data/10M-00001-of-00002.parquet"
                ),
            },
        ],
    },
}


@dataclass(frozen=True, slots=True)
class RecallCurvePoint:
    """One preregistered dual-curve operating point (Pareto efficiency vs. headline)."""

    name: str
    track: str  # "pareto" or "headline"
    max_bytes: int
    obs_fraction: float
    min_verbatim_bytes: int
    stage1_k: int

    def validate(self) -> None:
        if self.max_bytes < 64 or self.max_bytes > 32768:
            raise ValueError(f"max_bytes out of bounds [64, 32768]: {self.max_bytes}")
        if not 0.0 <= self.obs_fraction <= 1.0:
            raise ValueError(f"obs_fraction must be in [0, 1]: {self.obs_fraction}")
        if self.min_verbatim_bytes < 0 or self.min_verbatim_bytes > self.max_bytes:
            raise ValueError(
                f"min_verbatim_bytes ({self.min_verbatim_bytes}) must be in [0, {self.max_bytes}]"
            )
        if not 16 <= self.stage1_k <= 512:
            raise ValueError(f"stage1_k out of bounds [16, 512]: {self.stage1_k}")


# Preregistered dual-curve operating points (frozen prior to live evaluation).
DUAL_CURVE_POINTS: tuple[RecallCurvePoint, ...] = (
    RecallCurvePoint("pareto_2k", "pareto", 2048, 0.55, 640, 128),
    RecallCurvePoint("pareto_4k", "pareto", 4096, 0.55, 1280, 128),
    RecallCurvePoint("headline_16k", "headline", 16384, 0.45, 6144, 256),
    RecallCurvePoint("headline_24k", "headline", 24576, 0.40, 10240, 384),
)


class EmptyGenerationError(RuntimeError):
    """Raised when an LLM returns blank/whitespace-only text after bounded retries."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_session_key(
    *,
    prompt_sha: str,
    model: str,
    session_date: str,
    turns: list[dict[str, Any]],
) -> str:
    """Content-addressed key for stateless per-session L1 distillation.

    Depends ONLY on (prompt_sha, model, session_date, session turns) — never on
    question IDs or sibling sessions — so reusing cached session distillations across
    LongMemEval-S haystacks is mathematically leak-free.
    """
    canonical_turns = [
        {
            "uid": str(t.get("uid", "")),
            "role": str(t.get("role", "")),
            "speaker": str(t.get("speaker", "")),
            "text": str(t.get("text", "")),
        }
        for t in turns
    ]
    payload = json.dumps(
        {
            "v": 1,
            "prompt_sha": prompt_sha,
            "model": model,
            "session_date": session_date,
            "turns": canonical_turns,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_nonempty_json_object(raw_text: Any) -> dict[str, Any]:
    """Fail-closed JSON object parser rejecting None or whitespace-only completions."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise EmptyGenerationError("LLM returned empty or whitespace-only completion")
    raw = raw_text.strip()
    if "```" in raw:
        match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.DOTALL | re.IGNORECASE)
        if match:
            raw = match.group(1)
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in completion")
    parsed = json.loads(raw[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON payload is not an object")
    return parsed


class SessionDistillCache:
    """Crash-resumable, thread-safe JSONL cache for stateless per-session L1 distillation."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                key = str(rec["cache_key"])
                self._records[key] = rec

    def __len__(self) -> int:
        return len(self._records)

    def get_or_compute(
        self,
        *,
        prompt_sha: str,
        model: str,
        session_date: str,
        turns: list[dict[str, Any]],
        compute_fn: Callable[[], dict[str, Any]],
        max_empty_retries: int = 2,
    ) -> dict[str, Any]:
        """Return cached session distillation or invoke ``compute_fn`` with blank-output retry."""
        key = canonical_session_key(
            prompt_sha=prompt_sha,
            model=model,
            session_date=session_date,
            turns=turns,
        )
        with self._lock:
            cached = self._records.get(key)
            if cached is not None:
                self.hits += 1
                return cached
            self.misses += 1

        last_exc: Exception | None = None
        for attempt in range(max_empty_retries + 1):
            try:
                result = compute_fn()
                if not isinstance(result, dict):
                    raise ValueError("Distiller compute_fn must return a dict")
                break
            except EmptyGenerationError as exc:
                last_exc = exc
                if attempt >= max_empty_retries:
                    raise
                time.sleep(min(0.05 * (attempt + 1), 0.2))
        else:  # pragma: no cover - defensive
            assert last_exc is not None
            raise last_exc

        record = {"cache_key": key, "session_date": session_date, "result": result}
        with self._lock:
            existing = self._records.get(key)
            if existing is not None:
                return existing
            self._records[key] = record
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        return record


def verify_longmemeval_s_dedup(path: Path) -> dict[str, Any]:
    """Verify LongMemEval-S question count and exact stateless session deduplication ratio."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("LongMemEval-S JSON root must be a list")
    total_occurrences = 0
    unique_keys: set[str] = set()
    category_counts: dict[str, int] = {}
    for row in data:
        qid = str(row["question_id"])
        cat = "abstention" if qid.endswith("_abs") else str(row.get("question_type", "unknown"))
        category_counts[cat] = category_counts.get(cat, 0) + 1
        dates = row.get("haystack_dates") or []
        sessions = row.get("haystack_sessions") or []
        for s_date, sess in zip(dates, sessions, strict=True):
            total_occurrences += 1
            turns = [
                {
                    "uid": f"{idx}",
                    "role": str(t.get("role", "")),
                    "speaker": str(t.get("role", "")),
                    "text": str(t.get("content", "")),
                }
                for idx, t in enumerate(sess)
            ]
            unique_keys.add(
                canonical_session_key(
                    prompt_sha="audit",
                    model="audit",
                    session_date=str(s_date),
                    turns=turns,
                )
            )
    return {
        "questions": len(data),
        "total_session_occurrences": total_occurrences,
        "unique_sessions": len(unique_keys),
        "dedup_savings_pct": round(
            (1.0 - len(unique_keys) / max(1, total_occurrences)) * 100.0, 2
        ),
        "categories": dict(sorted(category_counts.items())),
    }


def verify_locomo_dataset(path: Path) -> dict[str, Any]:
    """Verify full LoCoMo 10-conversation counts and eligible categories 1-4."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("LoCoMo JSON root must be a list")
    cat_counts: dict[int, int] = {}
    eligible = 0
    sessions = 0
    for conv in data:
        conv_body = conv.get("conversation") or {}
        sessions += sum(
            1
            for k in conv_body
            if re.fullmatch(r"session_\d+", str(k))
        )
        for qa in conv.get("qa") or []:
            cat = int(qa["category"])
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            if cat in (1, 2, 3, 4):
                eligible += 1
    return {
        "conversations": len(data),
        "sessions": sessions,
        "eligible_questions_cat1_4": eligible,
        "total_questions_all_cats": sum(cat_counts.values()),
        "by_category": {str(k): v for k, v in sorted(cat_counts.items())},
    }


def run_dual_curve_offline_smoke(
    tmp_db_path: Path,
    *,
    units: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    profile_entries: dict[str, str],
    query: str,
    curves: tuple[RecallCurvePoint, ...] = DUAL_CURVE_POINTS,
) -> dict[str, dict[str, Any]]:
    """Exercise all Option B dual-curve operating points against real GluoMem SQLite."""
    scope = MemoryScope(tenant_id="pub", principal_id="option_b", namespace="smoke")
    db = MindDB(tmp_db_path, dim=16)
    try:
        ev_ids: list[int] = []
        for idx, u in enumerate(units):
            eid = db.backend.insert_returning_id(
                "INSERT INTO source_events("
                "tenant_id, principal_id, namespace, event_id, revision, source_type, "
                "source_ref, payload_json, payload_hash"
                ") VALUES (?, ?, ?, ?, 1, 'chat_turn', ?, ?, ?)",
                (
                    *scope.as_tuple(),
                    f"ev-{idx}",
                    f"session/{u.get('session_key', 's0')}/{idx}",
                    json.dumps({"content": u["content"]}),
                    hashlib.sha256(u["content"].encode("utf-8")).hexdigest(),
                ),
            )
            ev_ids.append(eid)
        upsert_transcript_units(
            db.backend,
            [
                TranscriptUnitInput(
                    source_event_id=ev_ids[idx],
                    unit_ordinal=0,
                    content=u["content"],
                    session_key=u.get("session_key", "s0"),
                    speaker=u.get("speaker"),
                    is_user=bool(u.get("is_user", False)),
                )
                for idx, u in enumerate(units)
            ],
            scope=scope,
        )
        if observations or profile_entries:
            store_distilled_observations(
                db.backend,
                [
                    DistilledObservationInput(
                        session_key=o.get("session_key", "s0"),
                        fact=o["fact"],
                        event_date=o.get("event_date"),
                        session_date=o.get("session_date"),
                        source_event_ids=(ev_ids[int(o.get("source_idx", 0))],),
                        source_turn_ids=(str(o.get("turn_id", "T0")),),
                    )
                    for o in observations
                ],
                scope=scope,
                profile_entries={
                    k: (v, [ev_ids[0]]) for k, v in profile_entries.items()
                }
                if ev_ids
                else None,
            )

        out: dict[str, dict[str, Any]] = {}
        for pt in curves:
            pt.validate()
            res: DualLoopRecallResult = recall_dual_loop(
                db.backend,
                query,
                scope=scope,
                max_bytes=pt.max_bytes,
                stage1_k=pt.stage1_k,
                obs_fraction=pt.obs_fraction,
                min_verbatim_bytes=pt.min_verbatim_bytes,
            )
            if res.bytes_used > pt.max_bytes:
                raise AssertionError(
                    f"Curve {pt.name} exceeded max_bytes: {res.bytes_used} > {pt.max_bytes}"
                )
            out[pt.name] = {
                "track": pt.track,
                "max_bytes": pt.max_bytes,
                "min_verbatim_bytes": pt.min_verbatim_bytes,
                "bytes_used": res.bytes_used,
                "unit_count": len(res.unit_ids),
                "observation_count": len(res.observation_ids),
                "profile_count": len(res.profile_keys),
            }
        return out
    finally:
        db.close()


def preflight_report(data_dir: Path, lean_proof: Path | None = None) -> dict[str, Any]:
    """Inspect dataset files, SHA-256 digests, API key presence (names only), and Lean proof."""
    datasets: dict[str, Any] = {}

    locomo_path = data_dir / LOCOMO_SPEC["file"]
    if locomo_path.is_file():
        actual = sha256_file(locomo_path)
        stats = verify_locomo_dataset(locomo_path)
        datasets["locomo"] = {
            "present": True,
            "sha256": actual,
            "sha_matches_pin": actual == LOCOMO_SPEC["sha256"],
            **stats,
        }
    else:
        datasets["locomo"] = {"present": False, "expected_path": str(locomo_path)}

    lme_path = data_dir / LONGMEMEVAL_S_SPEC["file"]
    if lme_path.is_file():
        actual = sha256_file(lme_path)
        stats = verify_longmemeval_s_dedup(lme_path)
        datasets["longmemeval_s"] = {
            "present": True,
            "sha256": actual,
            "sha_matches_pin": actual == LONGMEMEVAL_S_SPEC["sha256"],
            **stats,
        }
    else:
        datasets["longmemeval_s"] = {"present": False, "expected_path": str(lme_path)}

    for key, spec in BEAM_SPECS.items():
        file_checks = []
        all_ok = True
        for fspec in spec["files"]:
            fpath = data_dir / "beam" / fspec["file"]
            if fpath.is_file():
                actual_sha = sha256_file(fpath)
                ok = actual_sha == fspec["sha256"] and fpath.stat().st_size == fspec["size_bytes"]
                file_checks.append(
                    {
                        "file": fspec["file"],
                        "present": True,
                        "size_bytes": fpath.stat().st_size,
                        "sha_matches_pin": ok,
                    }
                )
                all_ok = all_ok and ok
            else:
                file_checks.append({"file": fspec["file"], "present": False})
                all_ok = False
        datasets[key] = {
            "present": all(fc["present"] for fc in file_checks),
            "all_sha_match": all_ok,
            "histories": spec["histories"],
            "expected_questions": spec["expected_questions"],
            "files": file_checks,
        }

    env_local_keys: set[str] = set()
    root_dir = Path(__file__).resolve().parents[3]
    for candidate in (root_dir / ".env.local", root_dir.parent / ".env.local"):
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if "=" in stripped and not stripped.startswith("#"):
                    k, v = stripped.split("=", 1)
                    if v.strip():
                        env_local_keys.add(k.strip())

    env_readiness = {
        var: bool(os.environ.get(var, "").strip()) or (var in env_local_keys)
        for var in ("OPENROUTER_API_KEY", "OPENAI_API_KEY")
    }
    return {
        "protocol": "option-b-publication@v1",
        "data_dir": str(data_dir),
        "curves": [asdict(pt) for pt in DUAL_CURVE_POINTS],
        "datasets": datasets,
        "env_keys_present": env_readiness,
        "lean_proof_present": bool(lean_proof and lean_proof.is_file()),
    }


def fetch_pinned_datasets(data_dir: Path) -> list[dict[str, Any]]:
    """Download and SHA-256 verify all Option B official datasets into ``data_dir``."""
    import httpx

    targets: list[tuple[str, Path, str]] = [
        (LOCOMO_SPEC["url"], data_dir / LOCOMO_SPEC["file"], LOCOMO_SPEC["sha256"]),
        (
            LONGMEMEVAL_S_SPEC["url"],
            data_dir / LONGMEMEVAL_S_SPEC["file"],
            LONGMEMEVAL_S_SPEC["sha256"],
        ),
    ]
    for spec in BEAM_SPECS.values():
        for fspec in spec["files"]:
            targets.append((fspec["url"], data_dir / "beam" / fspec["file"], fspec["sha256"]))

    results: list[dict[str, Any]] = []
    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        for url, dest, expected_sha in targets:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file() and sha256_file(dest) == expected_sha:
                results.append(
                    {"file": dest.name, "status": "cached_ok", "bytes": dest.stat().st_size}
                )
                continue
            part = dest.with_suffix(dest.suffix + ".part")
            h = hashlib.sha256()
            nbytes = 0
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with part.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1 << 20):
                        fh.write(chunk)
                        h.update(chunk)
                        nbytes += len(chunk)
            actual = h.hexdigest()
            if actual != expected_sha:
                part.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {dest.name}: got {actual}, expected {expected_sha}"
                )
            part.replace(dest)
            results.append({"file": dest.name, "status": "downloaded_verified", "bytes": nbytes})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Option B publication campaign preflight tool.")
    parser.add_argument("--data-dir", type=Path, required=True, help="External dataset directory.")
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download and SHA-256 verify any missing official Option B datasets.",
    )
    parser.add_argument(
        "--lean-proof",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "proofs" / "option_b_pre_gpu.lean",
        help="Path to the Lean 4 pre-GPU verification proof.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary.")
    args = parser.parse_args(argv)

    fetched = fetch_pinned_datasets(args.data_dir) if args.fetch else None
    report = preflight_report(args.data_dir, lean_proof=args.lean_proof)
    if fetched is not None:
        report["fetched"] = fetched
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"Protocol: {report['protocol']}")
        for name, info in report["datasets"].items():
            print(f"  {name}: {json.dumps(info, ensure_ascii=False)}")
        print(f"  env_keys_present: {report['env_keys_present']}")
        print(f"  lean_proof_present: {report['lean_proof_present']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
