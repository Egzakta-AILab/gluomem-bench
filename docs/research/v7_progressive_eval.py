"""Paired evaluation of Iteration A+B progressive, evidence-conditioned recall.

Compares four arms through the public ``EmbeddedMemoryClient`` + ``MemoryToolPack`` API:
  1. ``fixed_one``   — ``source_limit=1`` (single bounded witness)
  2. ``fixed_two``   — ``source_limit=2`` (two bounded witnesses)
  3. ``wide``        — default multi-source recall (now MaxSim-ranked in Iteration A)
  4. ``progressive`` — Step 1 ``source_limit=1, include_candidates=True`` followed by an
                       optional evidence-conditioned Step 2 delta fetch using
                       ``exclude_event_ids`` or ``only_event_ids`` (zero duplicate bytes).

Supports offline evidence-sufficiency simulation (default, runs everywhere with zero
external services) as well as live OpenAI-compatible agent/reader endpoints via
``--reader-endpoint`` and optional real ``TopKMultiVectorEncoder`` via ``--encoder-snapshot``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.harnesses.tools import MemoryToolPack
from gluomem.search.late_interaction import quantize_token_matrix
from gluomem.storage.scope import MemoryScope


class TokenAwareHashEmbedder(MockEmbedder):
    """Deterministic local token encoder for offline chunk/frame MaxSim testing."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__(dim=dim)

    @property
    def indexes_token_vectors(self) -> bool:
        return True

    def _token_matrix(self, text: str) -> np.ndarray:
        tokens = [t for t in text.casefold().split() if len(t) >= 2][:48]
        if not tokens:
            tokens = ["."]
        mat = np.zeros((len(tokens), self.dim), dtype=np.float32)
        for i, tok in enumerate(tokens):
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx_a = int.from_bytes(digest[:2], "little") % self.dim
            idx_b = int.from_bytes(digest[2:4], "little") % self.dim
            mat[i, idx_a] += 1.0
            mat[i, idx_b] += 0.5
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.where(norms > 1e-8, norms, 1.0)

    def encode_for_frame(self, text: str) -> tuple[np.ndarray, bytes | None]:
        mat = self._token_matrix(text)
        qmv = quantize_token_matrix(mat, dim=self.dim)
        mean = qmv.mean_f16.astype(np.float32)
        norm = float(np.linalg.norm(mean))
        return mean / max(norm, 1e-12), qmv.to_bytes()

    def encode_for_search(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        mat = self._token_matrix(text)
        mean = mat.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        return mean / max(norm, 1e-12), mat


@dataclass(frozen=True)
class Probe:
    family: str
    case_id: str
    scope: MemoryScope
    query: str
    required_terms: tuple[str, ...]
    forbidden_terms: tuple[str, ...] = ()
    max_bytes: int = 512


def _verify_citations(
    response: dict[str, Any],
    source_texts: dict[tuple[str, str], str],
    scope: MemoryScope,
) -> None:
    packet = response["packet"]
    for cite in response["citations"]:
        key = (scope.namespace, cite["event_id"])
        src = source_texts.get(key)
        if src is None:
            continue
        p_slice = packet[cite["packet_start"] : cite["packet_end"]]
        assert p_slice in src, f"Citation slice mismatch for {cite['event_id']}: {p_slice!r}"


def _llm_decide_next(
    endpoint: str,
    model: str,
    query: str,
    step1: dict[str, Any],
) -> tuple[str, str | None, int, int]:
    """Ask a live OpenAI-compatible reader whether Step 1 suffices or which event to open."""
    deferred = [c for c in step1.get("candidates", []) if not c.get("included")]
    manifest_lines = [
        f"- event_id={c['event_id']} participant={c.get('participant_id')} "
        f"observed_at={c.get('observed_at')} score_ratio={c.get('score_ratio')}"
        for c in deferred[:5]
    ]
    system = (
        "You inspect retrieved memory evidence for a question. "
        "If the evidence already answers every part of the question, output JSON: "
        '{"action":"stop"}. '
        "Otherwise, if a deferred candidate should be opened, output JSON: "
        '{"action":"open","event_id":"<id>"} or {"action":"next"}.'
    )
    user = (
        f"Question:\n{query}\n\n"
        f"Current evidence:\n{step1['packet']}\n\n"
        f"Deferred eligible candidates:\n" + ("\n".join(manifest_lines) or "(none)")
    )
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 64,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        json.dumps(payload).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=60) as resp:
        body = json.load(resp)
    content = body["choices"][0]["message"]["content"].strip()
    inp = int(body.get("usage", {}).get("prompt_tokens", 0))
    out = int(body.get("usage", {}).get("completion_tokens", 0))
    try:
        parsed = json.loads(content)
    except ValueError:
        return ("next" if deferred else "stop"), None, inp, out
    action = str(parsed.get("action", "stop"))
    ev = parsed.get("event_id")
    if action == "open" and isinstance(ev, str) and any(c["event_id"] == ev for c in deferred):
        return "open", ev, inp, out
    if action in ("next", "open") and deferred:
        return "next", None, inp, out
    return "stop", None, inp, out


def _seed_scenarios(
    client: EmbeddedMemoryClient,
) -> tuple[list[Probe], dict[tuple[str, str], str]]:
    probes: list[Probe] = []
    source_texts: dict[tuple[str, str], str] = {}

    def ingest(
        scope: MemoryScope,
        eid: str,
        ref: str,
        content: str,
        *,
        participant: str | None = None,
        timestamp: str | None = None,
    ) -> None:
        source_texts[(scope.namespace, eid)] = content
        if participant is not None:
            client.ingest_event(
                scope=scope,
                event_id=eid,
                source_ref=ref,
                messages=[
                    {
                        "message_id": "m1",
                        "role": "user",
                        "participant_id": participant,
                        "timestamp": timestamp,
                        "content": content,
                    }
                ],
            )
        else:
            client.ingest_event(
                scope=scope,
                event_id=eid,
                source_ref=ref,
                source_type="document",
                content=content,
            )

    # Family 1: Single-source multilingual facts (one witness suffices; extra witnesses are noise)
    single_scope = MemoryScope("eval", "agent", "single_source")
    single_cases = [
        (
            "atlas",
            "Atlas observatory mirror diameter is 4.2 meters in Chile.",
            "Atlas mirror diameter",
            ("4.2", "Chile"),
        ),
        (
            "katalog",
            "Зимски каталог излази 14. новембра у Београду.",
            "Зимски каталог датум Београд",
            ("14.", "Београду"),
        ),
        (
            "solar",
            "Solar array inverter warranty expires on 2029-08-30.",
            "Solar inverter warranty expires",
            ("2029-08-30",),
        ),
        (
            "velvet",
            "Velvet theater ticket booth opens at 18:15 CET.",
            "Velvet ticket booth opens",
            ("18:15",),
        ),
        (
            "river",
            "River ferry dock B-12 serves the northern island route.",
            "River ferry dock northern",
            ("B-12",),
        ),
        (
            "archive",
            "Архив кључева налази се у сефу 7Б на другом спрату.",
            "Архив кључева сеф спрат",
            ("7Б",),
        ),
    ]
    for eid, txt, q, req in single_cases:
        ingest(single_scope, eid, f"doc/{eid}", txt)
        probes.append(Probe("single_source", eid, single_scope, q, req, max_bytes=512))

    # Family 2: Multi-source split commitments + cross-speaker bilingual amendments + retraction
    handoff_specs = [
        ("orion", "Ana", "Marko", "Mila", "star chart", "Ivan", "Jelena", "atelier", "2026-07-10"),
        ("linden", "Tara", "Luka", "Hana", "herbarium", "Emil", "Rosa", "staklenik", "2026-07-12"),
        ("quartz", "Nora", "Petar", "Dara", "stone tray", "Vuk", "Sara", "radionica", "2026-07-15"),
        (
            "beacon",
            "Iva",
            "Stefan",
            "Eva",
            "lantern lens",
            "Filip",
            "Kaja",
            "svetionik",
            "2026-07-18",
        ),
        ("cedar", "Lena", "Goran", "Mina", "trail map", "Boris", "Una", "vidikovac", "2026-07-20"),
        (
            "copper",
            "Vesna",
            "Jovan",
            "Neda",
            "printing plate",
            "Teo",
            "Lara",
            "štamparija",
            "2026-07-22",
        ),
    ]
    for proj, spk1, spk2, actor, item, old_rcp, new_rcp, place, deadline in handoff_specs:
        h_scope = MemoryScope("eval", "agent", f"handoff_{proj}")
        ingest(
            h_scope,
            f"{proj}-plan",
            f"{proj}/plan",
            f"{proj} delivery plan: {actor} sends {item} to {old_rcp} by {deadline}.",
            participant=spk1,
            timestamp="2026-07-01T09:00:00Z",
        )
        ingest(
            h_scope,
            f"{proj}-amend",
            f"{proj}/amend",
            f"{proj} promena isporuke: novi primalac je {new_rcp}, mesto {place}.",
            participant=spk2,
            timestamp="2026-07-02T14:00:00Z",
        )
        ingest(
            h_scope,
            f"{proj}-noise",
            f"{proj}/noise",
            f"{proj} warehouse checked empty pallets yesterday.",
            participant="Ops",
            timestamp="2026-07-02T16:00:00Z",
        )
        ingest(
            h_scope,
            f"{proj}-withdrawn",
            f"{proj}/retracted",
            f"{proj} SECRET_WITHDRAWN recipient override.",
            participant="Audit",
            timestamp="2026-07-02T17:00:00Z",
        )
        client.retract_source(f"{proj}/retracted", scope=h_scope)
        probes.append(
            Probe(
                "split_handoff",
                proj,
                h_scope,
                f"{proj} delivery plan {item} primalac {new_rcp} mesto {deadline}",
                required_terms=(actor, item, deadline, new_rcp, place),
                forbidden_terms=("SECRET_WITHDRAWN",),
                max_bytes=512,
            )
        )

    # Family 3: Long documents (>2.5 KiB) with late-chunk evidence past byte 2,048
    long_scope = MemoryScope("eval", "agent", "long_chunk")
    long_cases = [
        ("contract-a", "KODEX-991", "Approved budget cap is 485000 EUR signed by Jelena."),
        ("contract-b", "SIGMA-404", "Final handover port is Rijeka berth 9 on 2026-09-14."),
        ("contract-c", "OMEGA-712", "Emergency failover region is Frankfurt-eu-central-2."),
        ("contract-d", "DELTA-308", "Primary acoustic sensor calibration offset is -1.75 dB."),
    ]
    filler = "Standard compliance preface and archival logistics boilerplate clause. " * 40
    for eid, code, clause in long_cases:
        full_text = f"Document {eid}. {filler} Addendum {code}: {clause}"
        ingest(long_scope, eid, f"long/{eid}", full_text)
        probes.append(
            Probe(
                "long_chunk",
                eid,
                long_scope,
                f"Addendum {code} {clause.split()[0]} {clause.split()[1]}",
                required_terms=(code,),
                max_bytes=240,
            )
        )

    return probes, source_texts


def run_eval(
    *,
    encoder_snapshot: Path | None = None,
    reader_endpoint: str | None = None,
    reader_model: str = "local",
    output_path: Path | None = None,
) -> dict[str, Any]:
    if encoder_snapshot is not None:
        from gluomem.search.late_interaction import TopKMultiVectorEncoder

        embedder: Any = TopKMultiVectorEncoder(
            encoder_snapshot, dim=256, device="cuda", index_token_vectors=True
        )
        dim = 256
    else:
        embedder = TokenAwareHashEmbedder(dim=32)
        dim = 32

    cfg = load_config(
        {
            "dspy.model": "deepseek-flash",
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": dim,
            "storage.vector_dim": dim,
            "write.source_first": True,
            "search.rerank.enabled": False,
            "chunking.enabled": True,
            "chunking.max_chars": 360,
            "chunking.overlap_chars": 40,
            "chunking.min_chunk_chars": 180,
        }
    )

    rows: list[dict[str, Any]] = []
    with (
        TemporaryDirectory() as td,
        EmbeddedMemoryClient.open(
            Path(td) / "progressive_eval.mind",
            cfg=cfg,
            embedder=embedder,
            reranker=None,
            extractors=None,
        ) as client,
    ):
        probes, source_texts = _seed_scenarios(client)
        for probe in probes:
            pack = MemoryToolPack(client, default_scope=probe.scope, include_extended_tools=True)
            arm_results: dict[str, dict[str, Any]] = {}

            for arm, limit in (("fixed_one", 1), ("fixed_two", 2), ("wide", None)):
                args: dict[str, Any] = {
                    "query": probe.query,
                    "max_bytes": probe.max_bytes,
                    "detail": "compact",
                }
                if limit is not None:
                    args["source_limit"] = limit
                resp = pack.dispatch("memory_recall_transcript", args)
                _verify_citations(resp, source_texts, probe.scope)
                wire_bytes = len(
                    json.dumps(resp, ensure_ascii=False, separators=(",", ":")).encode()
                )
                packet = resp["packet"]
                assert all(f not in packet for f in probe.forbidden_terms), (
                    f"Leak in {probe.case_id}"
                )
                complete = all(t in packet for t in probe.required_terms)
                arm_results[arm] = {
                    "complete": complete,
                    "calls": 1,
                    "wire_bytes": wire_bytes,
                    "packet_bytes": len(packet.encode("utf-8")),
                }

            # Arm 4: Evidence-conditioned progressive recall (Step 1 + optional Step 2 delta)
            step1 = pack.dispatch(
                "memory_recall_transcript",
                {
                    "query": probe.query,
                    "max_bytes": probe.max_bytes,
                    "source_limit": 1,
                    "detail": "compact",
                    "include_candidates": True,
                },
            )
            _verify_citations(step1, source_texts, probe.scope)
            combined_packet = step1["packet"]
            total_wire = len(json.dumps(step1, ensure_ascii=False, separators=(",", ":")).encode())
            calls = 1
            seen_events = [c["event_id"] for c in step1["citations"]]
            extra_tokens = 0

            if step1.get("deferred_sources", 0) > 0:
                if reader_endpoint:
                    action, target_eid, inp, out = _llm_decide_next(
                        reader_endpoint, reader_model, probe.query, step1
                    )
                    extra_tokens += inp + out
                else:
                    # Evidence-sufficiency oracle: open a second witness only when Step 1
                    # does not yet contain all required evidence terms.
                    need_more = not all(t in combined_packet for t in probe.required_terms)
                    action = "next" if need_more else "stop"
                    target_eid = None

                if action != "stop":
                    step2_args: dict[str, Any] = {
                        "query": probe.query,
                        "max_bytes": probe.max_bytes,
                        "source_limit": 1,
                        "detail": "compact",
                    }
                    if action == "open" and target_eid is not None:
                        step2_args["only_event_ids"] = [target_eid]
                    else:
                        step2_args["exclude_event_ids"] = seen_events
                    step2 = pack.dispatch("memory_recall_transcript", step2_args)
                    _verify_citations(step2, source_texts, probe.scope)
                    # Guarantee zero duplicate event re-transmission across steps.
                    step2_events = {c["event_id"] for c in step2["citations"]}
                    assert not (step2_events & set(seen_events)), "Duplicate witness returned!"
                    combined_packet = combined_packet + "\n" + step2["packet"]
                    total_wire += len(
                        json.dumps(step2, ensure_ascii=False, separators=(",", ":")).encode()
                    )
                    calls += 1

            assert all(f not in combined_packet for f in probe.forbidden_terms)
            arm_results["progressive"] = {
                "complete": all(t in combined_packet for t in probe.required_terms),
                "calls": calls,
                "wire_bytes": total_wire,
                "packet_bytes": len(combined_packet.encode("utf-8")),
                "controller_tokens": extra_tokens,
            }
            rows.append({"family": probe.family, "case_id": probe.case_id, "arms": arm_results})

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)

    summary: dict[str, Any] = {"total_cases": len(rows), "families": {}}
    for fam, fam_rows in by_family.items():
        summary["families"][fam] = {
            "n": len(fam_rows),
            "arms": {
                arm: {
                    "complete": sum(r["arms"][arm]["complete"] for r in fam_rows),
                    "mean_calls": round(fmean(r["arms"][arm]["calls"] for r in fam_rows), 2),
                    "mean_wire_bytes": round(
                        fmean(r["arms"][arm]["wire_bytes"] for r in fam_rows), 1
                    ),
                }
                for arm in ("fixed_one", "fixed_two", "wide", "progressive")
            },
        }
    summary["overall"] = {
        arm: {
            "complete": sum(r["arms"][arm]["complete"] for r in rows),
            "mean_calls": round(fmean(r["arms"][arm]["calls"] for r in rows), 2),
            "mean_wire_bytes": round(fmean(r["arms"][arm]["wire_bytes"] for r in rows), 1),
        }
        for arm in ("fixed_one", "fixed_two", "wide", "progressive")
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-snapshot", type=Path, default=None)
    parser.add_argument("--reader-endpoint", type=str, default=None)
    parser.add_argument("--reader-model", type=str, default="local")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = run_eval(
        encoder_snapshot=args.encoder_snapshot,
        reader_endpoint=args.reader_endpoint,
        reader_model=args.reader_model,
        output_path=args.output,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
