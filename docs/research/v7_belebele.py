"""Replay four aligned Belebele languages through ordinary GluoMem writes and reads."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

LANGS = ("eng_Latn", "srp_Cyrl", "spa_Latn", "arb_Arab")
FILES = dict(
    zip(
        LANGS,
        (
            "15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31",
            "6c12d27225f67fc991c184f1055d7f62c3f079de376017a79e702087639812d0",
            "04741f3bc179d9d21a71d5fc0fa3eb1873986d0bef1ad47fbbbb3f710428a5b9",
            "a2282b0974826172b1ce76a5d9e362091cfc8a7a25023df2d011f88f588b56e0",
        ),
        strict=True,
    )
)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load(data):
    languages = {}
    for lang, expected in FILES.items():
        raw = (data / f"{lang}.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Input checksum mismatch for {lang}")
        rows = [json.loads(line) for line in raw.splitlines()]
        indexed = {(r["link"], r["question_number"]): r for r in rows}
        if len(indexed) != 900 or (languages and indexed.keys() != languages[LANGS[0]].keys()):
            raise ValueError(f"Misaligned or duplicate questions in {lang}")
        languages[lang] = indexed
    return languages


def encode(args, languages):
    from gluomem.search.late_interaction import TopKMultiVectorEncoder

    encoder = TopKMultiVectorEncoder(args.model, dim=256, batch_size=16, device=args.device)
    docs = sorted(
        {r["flores_passage"].strip() for lang in LANGS[:2] for r in languages[lang].values()}
    )
    queries = sorted({r["question"] for rows in languages.values() for r in rows.values()})
    cache = {}
    for role, texts in (("doc", docs), ("query", queries)):
        for offset in range(0, len(texts), 64):
            batch = texts[offset : offset + 64]
            if role == "doc":
                vectors = [v.mean_f16 for v in encoder.encode_documents(batch)]
            else:
                vectors = [v.mean(axis=0) for v in encoder.encode_queries(batch)]
            for t, v in zip(batch, vectors, strict=True):
                v = np.asarray(v, dtype=np.float32)
                cache[role + digest(t)] = v / max(float(np.linalg.norm(v)), 1e-12)
        print(f"Encoded {len(texts)} {role} strings", flush=True)
    np.savez(args.cache, **cache)


class CachedEncoder:
    """Exact replay of the normalized, role-specific TopK mean vectors."""

    dim = 256

    def __init__(self, archive):
        self.vectors = {key: archive[key] for key in archive.files}
        self.live = None

    def embed(self, text):
        return self.vectors["doc" + digest(text)]

    def embed_batch(self, texts):
        return [self.embed(t) for t in texts]

    def embed_query(self, text):
        if self.live is not None:
            return self.live.embed_query(text)
        return self.vectors["query" + digest(text)]


class PipeEncoder:
    """Time a live device hosted in a second local Python environment."""

    def __init__(self, process):
        self.process = process

    def embed_query(self, text):
        self.process.stdin.write(json.dumps(text) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Encoder subprocess exited without returning a query vector")
        return np.asarray(json.loads(line), dtype=np.float32)


def serve_queries(model, device):
    from gluomem.search.late_interaction import TopKMultiVectorEncoder

    encoder = TopKMultiVectorEncoder(Path(model), dim=256, device=device, batch_size=1)
    for line in sys.stdin:
        print(json.dumps(encoder.embed_query(json.loads(line)).tolist()), flush=True)


def profile(args, languages):
    """Single-query warm inference, including normalization and the device-to-host copy."""
    from gluomem.search.late_interaction import TopKMultiVectorEncoder

    live = TopKMultiVectorEncoder(args.model, dim=256, device=args.device, batch_size=1)
    live.encode_query("warmup")
    with np.load(args.cache) as archive, args.output.open("w", encoding="utf-8") as out:
        for lang, panel in languages.items():
            items = sorted(panel.items(), key=lambda item: digest(str(item[0])))[: args.sample]
            for (article, q), row in items:
                query = row["question"]
                start = time.perf_counter()
                v = live.encode_query(query).mean(axis=0)
                v /= max(float(np.linalg.norm(v)), 1e-12)
                elapsed = 1000 * (time.perf_counter() - start)
                original = archive["query" + digest(query)]
                out.write(
                    json.dumps(
                        {
                            "article": digest(article),
                            "q": q,
                            "query": lang,
                            "ms": round(elapsed, 3),
                            "cosine": float(v @ original),
                        }
                    )
                    + "\n"
                )


def replay(args, languages):
    from tempfile import TemporaryDirectory

    from gluomem.client.sdk import EmbeddedMemoryClient
    from gluomem.config.app_config import load_config
    from gluomem.harnesses.tools import MemoryToolPack

    cfg = load_config(
        {
            "dspy.model": "deepseek-flash",  # Required configuration field, extraction is disabled.
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 256,
            "storage.vector_dim": 256,
            "write.source_first": True,
            "chunking.enabled": False,
            "search.rerank.enabled": False,
            "search.fts_or_fill_partial_results": True,
        }
    )
    with np.load(args.cache) as archive:
        encoder = CachedEncoder(archive)
    tokenizer = None
    if args.wire_tokenizer:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.wire_tokenizer))
    if args.model is not None and not args.encoder_python:
        import torch
        from gluomem.search.late_interaction import TopKMultiVectorEncoder

        if args.device == "cpu":
            torch.set_num_threads(4)
        encoder.live = TopKMultiVectorEncoder(args.model, dim=256, device=args.device, batch_size=1)
        encoder.embed_query("warmup")
    # Fresh stores on every run. Source references are opaque to the retriever.
    from contextlib import ExitStack

    with (
        ExitStack() as resources,
        TemporaryDirectory() as scratch,
        args.output.open("w", encoding="utf-8") as out,
    ):
        if args.encoder_python:
            process = resources.enter_context(
                subprocess.Popen(
                    [
                        str(args.encoder_python),
                        "-B",
                        __file__,
                        "serve-query",
                        str(args.model),
                        args.device,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                )
            )
            encoder.live = PipeEncoder(process)
            encoder.embed_query("warmup")
        for source_lang in LANGS[:2]:
            source = languages[source_lang]
            passages = {key[0]: r["flores_passage"].strip() for key, r in source.items()}
            passages_by_id = {digest(link): passage for link, passage in passages.items()}
            targets = LANGS if source_lang == LANGS[0] else LANGS[:2]
            with EmbeddedMemoryClient.open(
                Path(scratch) / f"{source_lang}.mind",
                cfg=cfg,
                embedder=encoder,
                reranker=None,
                extractors=None,
            ) as client:
                frame_articles = {}
                pack = MemoryToolPack(
                    client, default_scope=client.store.scope, include_extended_tools=True
                )
                for link, passage in sorted(passages.items()):
                    eid = digest(link)
                    written = client.ingest_event(
                        event_id=eid,
                        source_ref=eid,
                        source_type="document",
                        kind="episode",
                        content=passage,
                    )
                    for frame in written.frames:
                        frame_articles[frame.id] = eid
                for lang in targets:
                    hits = Counter()
                    questions = sorted(languages[lang].items())
                    if args.sample:
                        questions = sorted(questions, key=lambda item: digest(str(item[0])))[
                            : args.sample
                        ]
                    for key, row in questions:
                        result = client.recall_dual_loop(row["question"], max_bytes=args.budget)
                        ranked = client.search.search(
                            row["question"], scope=client.store.scope, limit=32
                        )
                        baseline_ids = list(
                            dict.fromkeys(frame_articles[h.frame.id] for h in ranked.hits)
                        )
                        baseline_lines = []
                        baseline_packet_ids = []
                        room = args.budget
                        for article in baseline_ids:
                            line = (
                                passages_by_id[article].encode()[: room - 1].decode(errors="ignore")
                            )
                            if not line.strip():
                                break
                            baseline_lines.append(line)
                            baseline_packet_ids.append(article)
                            room -= len(line.encode()) + 1
                            if room <= 1:
                                break
                        evidence_ids = [c.event_id for c in result.citations]
                        evidence_ok = all(
                            result.packet[c.packet_start : c.packet_end]
                            == passages_by_id[c.event_id][c.span_start : c.span_end]
                            for c in result.citations
                        )
                        gold = digest(key[0])
                        scored = {
                            "source": source_lang,
                            "query": lang,
                            "article": gold,
                            "q": key[1],
                            "packet": result.packet,
                            "ids": evidence_ids,
                            "ms": result.latency_ms,
                            "frame_ranking": baseline_ids,
                            "baseline_ids": baseline_packet_ids,
                            "baseline_packet": "\n".join(baseline_lines),
                            "bytes": result.bytes_used,
                            "hit": gold in evidence_ids,
                        }
                        if tokenizer is not None:
                            compact = pack.dispatch(
                                "memory_recall_transcript",
                                {
                                    "query": row["question"],
                                    "max_bytes": args.budget,
                                    "detail": "compact",
                                },
                            )
                            if compact["packet"] != result.packet or [
                                (
                                    c["event_id"],
                                    c["revision"],
                                    c["frame_id"],
                                    c["packet_start"],
                                    c["packet_end"],
                                )
                                for c in compact["citations"]
                            ] != [
                                (c.event_id, c.revision, c.frame_id, c.packet_start, c.packet_end)
                                for c in result.citations
                            ]:
                                raise ValueError(
                                    "Compact response changed the evidence or quote handles"
                                )
                            scored["compact_tokens"] = len(
                                tokenizer.encode(
                                    json.dumps(compact, ensure_ascii=False, separators=(",", ":")),
                                    add_special_tokens=False,
                                ).ids
                            )
                            scored["wire_tokens"] = len(
                                tokenizer.encode(
                                    result.model_dump_json(), add_special_tokens=False
                                ).ids
                            )
                            scored["packet_tokens"] = len(
                                tokenizer.encode(result.packet, add_special_tokens=False).ids
                            )
                        if not evidence_ok or result.bytes_used > args.budget:
                            raise ValueError("Invalid evidence packet")
                        out.write(json.dumps(scored, ensure_ascii=False) + "\n")
                        hits["correct_passage"] += scored["hit"]
                        hits["queries"] += 1
                    out.flush()
                    print(source_lang, lang, dict(hits), flush=True)


def main():
    if sys.argv[1:2] == ["serve-query"]:
        serve_queries(*sys.argv[2:])
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("encode", "replay", "profile"))
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--encoder-python", type=Path, help="Run live query inference in this interpreter"
    )
    p.add_argument(
        "--wire-tokenizer",
        type=Path,
        help="Count the complete SDK response and packet with this tokenizer.json",
    )
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--sample", type=int, help="Number of questions per direction for a timing run")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.encoder_python and (a.stage != "replay" or not a.model):
        p.error("--encoder-python requires replay and --model")
    if a.stage in ("encode", "profile") and not a.model:
        p.error("encode and profile require --model")
    if a.stage in ("replay", "profile") and not a.output:
        p.error("replay and profile require --output")
    start = time.perf_counter()
    {"encode": encode, "replay": replay, "profile": profile}[a.stage](a, load(a.data))
    print(f"Elapsed seconds: {time.perf_counter() - start:.2f}")


if __name__ == "__main__":
    main()
