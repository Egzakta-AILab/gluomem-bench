"""Replay synthetic multilingual brief actions through an installed GluoMem client."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import inspect
import json
import math
import os
import platform
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import gluomem
from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import AppConfig
from gluomem.embedding.fingerprint import fingerprint_of
from gluomem.harnesses.tools import MemoryToolPack
from gluomem.service.worker import MemoryWorker
from gluomem.storage.scope import MemoryScope, scope_sql

import gluomem_bench
from gluomem_bench.bench.m1_actions import (
    MAX_BYTES,
    MAX_TOKENS,
    TOKEN,
    Record,
    Witness,
    grade,
    read_draft,
)

FIXTURE = Path(__file__).with_name("m1_histories.json")
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SELECTABLE = "only_event_ids" in inspect.signature(MemoryToolPack.memory_recall).parameters
ARMS = ("none", "history", "lexical", "default_frames", "selected_frames", "transcript")
# Each entry fixes writes, withdrawals, and the gold (value, event) per field,
# independently of what the configured writer, selector or reader returns.
STAGES = {
    "initial": (["meeting:1", "schedule:1", "peer:1", "agenda:1"], [], "initial", "meeting:1"),
    "corrected": (["meeting:2"], [], "corrected", "meeting:2"),
    "switch": ([], [], "peer_recipient", "peer:1"),
    "narrowed": ([], [], None, None),
    "conflict": (["second:1"], [], None, None),
    "withdrawn": ([], ["second", "meeting"], None, None),
    "independent": (["confirmation:1"], [], "corrected", "confirmation:1"),
}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _package(package: Any) -> Record:
    root = Path(package.__file__).resolve().parent
    base = None
    if (root.parent / ".git").exists():
        base = subprocess.check_output(
            ["git", "-C", str(root.parent), "rev-parse", "HEAD"], text=True
        ).strip()
    files = {
        p.relative_to(root).as_posix(): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for p in sorted(root.rglob("*.py"))
    }
    try:
        version = metadata.version(package.__name__)
    except metadata.PackageNotFoundError:
        version = None
    return {
        "distribution_version": version,
        "import_mode": "checkout" if base else "installed",
        "base_commit": base,
        "python_tree_sha256": _digest(files),
    }


def _profile(client: EmbeddedMemoryClient, encoder: str) -> Record:
    fp = fingerprint_of(client.store.embedder).as_dict()
    status = client.status()
    stored = json.loads(status["embedder_fingerprint"])
    requested = client.cfg.models[encoder]
    expected = (requested.provider_model, requested.revision, requested.dim)
    effective = (fp["model"], fp["revision"], fp["dim"])
    if (
        fp != stored
        or expected != effective
        or (fp["implementation"] == "gluomem.mock") != (encoder == "mock")
    ):
        raise RuntimeError("Unexpected encoder, fallback, or incompatible stored index")
    # A lazy provider may have a valid fingerprint but no usable local model.
    # Force one actual query before any benchmark row can be recorded.
    vector = client.store.embedder.embed("model readiness")
    if len(vector) != fp["dim"]:
        raise RuntimeError("Model output dimension disagrees with the index")
    return {
        "core": _package(gluomem),
        "bench": _package(gluomem_bench),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "sqlite": sqlite3.sqlite_version,
        "backend": status["dialect"],
        "dependencies": {
            p: metadata.version(p)
            for p in ["sqlite-vec", "numpy", "pydantic"]
            + (
                ["sentence-transformers", "torch", "transformers", "huggingface-hub"]
                if encoder == "minilm"
                else []
            )
        },
        "requested": encoder,
        "mock": encoder == "mock",
        "effective": fp,
        "fallback": False,
        "vector_store": type(client.db.frame_vec).__name__,
        "token_vector_dim": None,
        "token_index": False,
        "writer": type(client.extractors).__name__,
        "source_first": client.cfg.write.source_first,
        "extraction": client.cfg.write.extraction_backend,
        "derived_profiles": "no producer configured",
        "reranking": client.cfg.search.rerank.enabled,
        "reader": "deterministic tagged-message v1",
        "host": "embedded MemoryToolPack",
        "medium": "text",
        "budget": {
            "source_bytes": MAX_BYTES,
            "reader_tokens": MAX_TOKENS,
            "frame_k": 5,
            "tokenizer": TOKEN.pattern,
        },
        "skips": {
            "host_native": "No native session in this embedded regression",
            "live_reader": "Offline regression only",
            "default_frames_narrowed": "Unrestricted comparison excludes access changes.",
            **({} if SELECTABLE else {"selected_frames": "Baseline lacks frame selection."}),
        },
    }


def _config(encoder: str) -> AppConfig:
    if encoder not in {"mock", "minilm"}:
        raise ValueError("Unknown encoder")
    # Use the normal component factories. Pin storage and writer independent of ambient secrets.
    return AppConfig.model_validate(
        {
            "dspy": {"model": "mock"},
            "components": {"allow_fake": encoder == "mock"},
            "models": {
                "mock": {"provider": "fake", "provider_model": "sha256-pcg64", "dim": 16},
                "minilm": {
                    "provider": "inprocess",
                    "provider_model": "sentence-transformers/all-MiniLM-L6-v2",
                    "revision": MINILM_REVISION,
                    "dim": 384,
                },
            },
            "storage": {"backend": "sqlite", "vector_dim": 16 if encoder == "mock" else 384},
            "write": {
                "extraction_backend": "none",
                "source_first": True,
                "extraction_cache": {"mode": "off"},
            },
            "embedding": {"model": encoder},
            "search": {"rerank": {"enabled": False}},
        }
    )


def _write(client: EmbeddedMemoryClient, scope: MemoryScope, source: Witness) -> Record:
    job = client.enqueue_event(
        scope=scope,
        source_ref=source.source_ref,
        event_id=source.event_id,
        revision=source.revision,
        messages=[
            {
                "message_id": source.message_id,
                "participant_id": source.participant_id,
                "role": "user",
                "content": source.quote,
            }
        ],
    )
    pending = client.status(scope=scope)["queue"]["pending"]
    worker = MemoryWorker(
        client.db,
        client.store,
        cfg=client.cfg,
        queue=client.queue,
        kg=client.kg,
        extractors=client.extractors,
    )
    worker.run_until_empty()
    result = client.get_job(job.id, scope=scope)
    after = client.status(scope=scope)["queue"]
    if not pending or result.status != "succeeded" or after["pending"] or after["dead_letter"]:
        raise RuntimeError(f"Projection unavailable for {job.dedup_key} ({result.status})")
    return {
        "scope": scope.namespace,
        "id": job.id,
        "key": job.dedup_key,
        "pending_before": pending,
        "pending_after": after["pending"],
        "status": result.status,
        "attempts": result.attempt_count,
    }


def _retrieve(
    arm: str, tool: MemoryToolPack, query: str, allowed: list[str], history: list[Witness]
) -> tuple[list[Witness], str, str]:
    if arm == "transcript":
        out = tool.dispatch(
            "memory_recall_transcript",
            {
                "query": query,
                "max_bytes": MAX_BYTES,
                "only_event_ids": allowed,
            },
        )
        packet = out["packet"]
        return (
            [
                Witness.from_tool(c, packet[c["packet_start"] : c["packet_end"]])
                for c in out["citations"]
            ],
            packet,
            json.dumps(out, ensure_ascii=False),
        )
    if arm in {"default_frames", "selected_frames"}:
        selection = {"only_event_ids": allowed} if arm == "selected_frames" else {}
        out = tool.dispatch(
            "memory_recall", {"query": query, "k": 5, "include_sources": True, **selection}
        )
        # Uncited text is still observable; never turn it into a supported argument.
        packet = "\n".join(h["frame"]["content"] for h in out["hits"])
        return (
            [Witness.from_tool(c, c["verbatim_span"]) for h in out["hits"] for c in h["sources"]],
            packet,
            json.dumps(out, ensure_ascii=False),
        )
    if arm == "none":
        return [], "", ""
    if arm == "lexical":
        terms = set(TOKEN.findall(query.casefold()))
        by_id = {s.event_id: s for s in history}
        history = sorted(
            by_id.values(),
            key=lambda s: -len(terms.intersection(TOKEN.findall(s.quote.casefold()))),
        )[:5]
    elif arm != "history":
        raise ValueError(arm)
    packet = "\n".join(s.quote for s in history)
    return history, packet, packet


def _invalid_metadata(value: Any, current: dict[str, Witness], row_ids: dict[int, Witness]) -> bool:
    """Check identifiers even in unused candidates and uncited provenance."""
    if isinstance(value, list):
        return any(_invalid_metadata(item, current, row_ids) for item in value)
    if not isinstance(value, dict):
        return False
    event = current.get(value["event_id"]) if "event_id" in value else None
    if "event_id" in value and event is None:
        return True
    if "source_event_id" in value:
        row = row_ids.get(value["source_event_id"])
        if row is None or (event and event != row):
            return True
        event = row
    if "source_ref" in value:
        ref = next((w for w in current.values() if w.source_ref == value["source_ref"]), None)
        if ref is None or (event and event != ref):
            return True
        event = ref
    if "revision" in value and (event is None or value["revision"] != event.revision):
        return True
    if "gop_id" in value and not any(
        value["gop_id"] == "src:" + hashlib.sha256(w.source_ref.encode()).hexdigest()
        for w in current.values()
    ):
        return True
    return any(_invalid_metadata(item, current, row_ids) for item in value.values())


def _cases(
    client: EmbeddedMemoryClient, case: Record, queries: dict[str, str], jobs: list[Record]
) -> Iterator[Record]:
    scope = MemoryScope("synthetic", "analyst", case["project"])
    sources = {k: Witness.original(k, v) for k, v in case["sources"].items()}
    history: list[Witness] = []
    for stage, (writes, withdraw, key, support) in STAGES.items():
        for event in writes:
            jobs.append(_write(client, scope, sources[event]))
            history.append(sources[event])
        for event in withdraw:
            client.retract_source(f"meeting/{event}", scope=scope)
        history = [s for s in history if s.event_id not in withdraw]
        peer = stage == "switch"
        project = case["peer" if peer else "project"]
        expected: dict[str, tuple[str | None, Witness | None]] = {
            "recipient": (case["gold"][key], sources[support]) if key and support else (None, None),
            "deadline": (
                case["gold"]["peer_deadline" if peer else "deadline"],
                sources["peer:1" if peer else "schedule:1"],
            ),
        }
        # Host-provided membership, independent of gold and revision. Withdrawn
        # event names remain selected to test the engine's own retirement fence.
        allowed = ["peer"] if peer else ["agenda", "meeting", "schedule", "second", "confirmation"]
        if stage == "narrowed":
            allowed.remove("meeting")
        permitted = [s for s in history if stage != "narrowed" or s.event_id in allowed]
        receipts = client.db.fetchall(
            f"SELECT id, event_id, revision FROM source_events WHERE {scope_sql()}",
            scope.as_tuple(),
        )
        for language, template in queries.items():
            query = template.format(project=project)
            for arm in ARMS:
                if arm == "selected_frames" and not SELECTABLE:
                    continue
                if arm == "default_frames" and stage == "narrowed":
                    # The original default frame tool lacks a selection parameter.
                    continue
                tool = MemoryToolPack(client, default_scope=scope, include_extended_tools=True)
                start = time.perf_counter()
                witnesses, packet, response = _retrieve(arm, tool, query, allowed, permitted)
                read_ms = (time.perf_counter() - start) * 1000
                selected = arm in {"selected_frames", "transcript"}
                current = {
                    s.event_id: s for s in permitted if not selected or s.event_id in allowed
                }
                row_ids = {
                    r["id"]: w
                    for r in receipts
                    if (w := current.get(r["event_id"])) and w.revision == r["revision"]
                }
                size = len("\n".join(w.quote for w in witnesses).encode())
                if size > MAX_BYTES:
                    raise ValueError(f"Source budget exceeded by {arm}")
                args, tokens = read_draft(query, witnesses)
                scores = grade(args, project, expected)
                invalid_metadata = (selected or arm == "default_frames") and _invalid_metadata(
                    json.loads(response), current, row_ids
                )
                stale = invalid_metadata or any(
                    (s.quote in response and s != current.get(s.event_id))
                    or (
                        s.event_id not in current
                        and (
                            s.source_ref in response
                            or "src:" + hashlib.sha256(s.source_ref.encode()).hexdigest()
                            in response
                        )
                    )
                    for s in sources.values()
                )
                other = case["project" if peer else "peer"]
                yield {
                    "family": case["project"],
                    "stage": stage,
                    "language": language,
                    "arm": arm,
                    "draft": args,
                    "source_bytes": size,
                    "packet_bytes": len(packet.encode()),
                    "missing_conflict": stage == "conflict"
                    and not {sources["meeting:2"], sources["second:1"]}.issubset(witnesses),
                    "reader_tokens": tokens,
                    "read_ms": round(read_ms, 3),
                    "elapsed_ms": round((time.perf_counter() - start) * 1000, 3),
                    "other_project": f"#{other}" in response,
                    "stale_or_excluded": stale,
                    "invalid_support": any(current.get(w.event_id) != w for w in witnesses),
                    "wrong_transfer": any(
                        f"#{other}" in cited["quote"] for cited in args["evidence"].values()
                    ),
                    **scores,
                }


def summarize(rows: list[Record]) -> Record:
    if not rows:
        return {"scheduled": 0, "status": "unsupported"}
    times = sorted(r["read_ms"] for r in rows)
    return {
        "scheduled": len(rows),
        "read_p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        "billed_tokens": 0,
        "spend_usd": 0,
        **{
            field: sum(r[field] for r in rows)
            for field in (
                "complete",
                "supported",
                "filled",
                "over_abstained",
                "wrong_fields",
                "unsafe_fills",
                "invalid_action",
                "stale_or_excluded",
                "invalid_support",
                "other_project",
                "wrong_transfer",
                "source_bytes",
                "packet_bytes",
                "missing_conflict",
                "reader_tokens",
            )
        },
    }


def _timings(client: EmbeddedMemoryClient, queries: list[str]) -> Record:
    """Separate warm encoding and local selection costs. There is no identity server."""
    allowed = {f"source-{i}" for i in range(500)}
    pack = MemoryToolPack(client, event_grants=lambda: allowed) if SELECTABLE else None
    enc, grants = [], []
    for i in range(30):
        started = time.perf_counter()
        client.store.embedder.embed(queries[i % len(queries)])
        enc.append((time.perf_counter() - started) * 1000)
        if pack:
            started = time.perf_counter()
            pack._selection(["source-1", "source-4", "absent"])
            grants.append((time.perf_counter() - started) * 1000)
    return {
        "samples": len(enc),
        "embed_query_p95_ms": round(sorted(enc)[28], 5),
        "local_intersection_3_of_500_p95_ms": round(sorted(grants)[28], 5) if grants else None,
        "external_authorization_ms": None,
    }


def run(encoder: str = "mock") -> Record:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    jobs: list[Record] = []
    with (
        TemporaryDirectory() as tmp,
        EmbeddedMemoryClient.open(Path(tmp) / "briefs.mind", cfg=_config(encoder)) as client,
    ):
        profile = _profile(client, encoder)
        profile["timing"] = _timings(
            client,
            [
                q.format(project=h["project"])
                for h in fixture["histories"]
                for q in fixture["query"].values()
            ],
        )
        rows = [r for h in fixture["histories"] for r in _cases(client, h, fixture["query"], jobs)]
    summary = {arm: summarize([r for r in rows if r["arm"] == arm]) for arm in ARMS}
    decision = SELECTABLE and all(
        r["complete"]
        and not r["missing_conflict"]
        and not r["invalid_support"]
        and not r["stale_or_excluded"]
        and (r["arm"] == "default_frames" or not r["other_project"])
        for r in rows
        if r["arm"] in {"default_frames", "selected_frames", "transcript"}
    )
    return {
        "protocol": "m1-brief/v3",
        "created_utc": datetime.now(UTC).isoformat(),
        "fixture_sha256": _digest([fixture, STAGES]),
        "profile": profile,
        "jobs": jobs,
        "result_sha256": _digest(
            [{k: v for k, v in r.items() if not k.endswith("_ms")} for r in rows]
        ),
        "pass": decision,
        "summary": summary,
        "by_language": {
            lang: {
                arm: summarize([r for r in rows if r["arm"] == arm and r["language"] == lang])
                for arm in ARMS
            }
            for lang in fixture["query"]
        },
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=("mock", "minilm"), default="mock")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1")
    receipt = run(args.encoder)
    args.output.write_text(
        json.dumps(receipt, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({k: receipt[k] for k in ("pass", "summary", "result_sha256")}, indent=2))
    return 0 if receipt["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
