"""Replay the selected policy through indexed writes and the public SDK."""

import argparse
import base64
import gzip
import json
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from v7_belebele import LANGS, digest, load
from v7_focus import ordering, packet


def worker(snapshot):
    from gluomem.search.late_interaction import TopKMultiVectorEncoder

    encoder = TopKMultiVectorEncoder(snapshot, dim=256, device="cuda")
    for line in sys.stdin:
        query = json.loads(line)
        tokens = encoder.encode_query(query).astype("<f4")
        print(base64.b64encode(tokens.tobytes()).decode(), flush=True)


class IndexedEncoder:
    dim = 256

    def __init__(self, means, tokens, process):
        self.means = means
        self.tokens = tokens
        self.process = process

    def embed(self, text):
        return self.means["doc" + digest(text)]

    def embed_batch(self, texts):
        return [self.embed(text) for text in texts]

    def encode_for_frame(self, text):
        return self.embed(text), self.tokens["doc" + digest(text)].tobytes()

    def encode_for_search(self, text):
        k = "query" + digest(text)
        if self.process is None:
            return self.means[k], self.tokens[k].astype(np.float32)
        self.process.stdin.write(json.dumps(text) + "\n")
        self.process.stdin.flush()
        raw = self.process.stdout.readline()
        if not raw:
            raise RuntimeError("Query encoder exited")
        mat = np.frombuffer(base64.b64decode(raw), dtype="<f4").reshape(-1, self.dim)
        pooled = mat.mean(axis=0)
        return pooled / np.linalg.norm(pooled), mat

    def embed_query(self, text):
        return self.encode_for_search(text)[0]


def replay(a):
    from gluomem.client.sdk import EmbeddedMemoryClient
    from gluomem.config.app_config import load_config
    from gluomem.harnesses.tools import MemoryToolPack
    from tokenizers import Tokenizer

    data = load(a.data)
    selected = json.loads(a.selection.read_text())
    count, budget = {"one": (1, 2048), "two": (2, 2048), "short": (2, 768)}[selected["packing"]]
    tokenizer = Tokenizer.from_file(str(a.snapshot / "tokenizer.json"))
    cfg = load_config(
        {
            "dspy.model": "deepseek-flash",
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
    panels = defaultdict(list)
    with gzip.open(a.ranks, "rt", encoding="utf-8") as f:
        for r in map(json.loads, f):
            panels[r["source"], r["query"]].append(r)
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(TemporaryDirectory()))
        out = stack.enter_context(gzip.open(a.output, "wt", encoding="utf-8"))
        process = None
        if a.encoder_python:
            process = stack.enter_context(
                subprocess.Popen(
                    [str(a.encoder_python), "-B", __file__, "worker", str(a.snapshot)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                )
            )
        with np.load(a.cache) as m, np.load(a.tokens) as t:
            enc = IndexedEncoder({k: m[k] for k in m.files}, {k: t[k] for k in t.files}, process)
        if process:
            enc.encode_for_search("warmup")
        for s in LANGS[:2]:
            links = {digest(k[0]): k[0] for k in data[s]}
            sources = {digest(k[0]): r["flores_passage"].strip() for k, r in data[s].items()}
            with EmbeddedMemoryClient.open(
                scratch / f"{s}.mind", cfg=cfg, embedder=enc, reranker=None, extractors=None
            ) as client:
                for eid in sorted(links, key=links.get):
                    client.ingest_event(
                        event_id=eid,
                        source_ref=eid,
                        source_type="document",
                        kind="episode",
                        content=sources[eid],
                    )
                pack = MemoryToolPack(
                    client, default_scope=client.store.scope, include_extended_tools=True
                )
                storage = client.db.backend.fetchone(
                    "SELECT COUNT(*) AS n, SUM(length(multivec_blob)) AS b FROM frame_token_vectors"
                )
                assert storage["n"] == len(sources)
                for lang in LANGS if s == LANGS[0] else LANGS[:2]:
                    sample = panels[s, lang]
                    if a.sample:
                        sample = sorted(
                            sample, key=lambda r: digest(str((links[r["article"]], r["q"])))
                        )[: a.sample]
                    for i, r in enumerate(sample):
                        q = data[lang][links[r["article"]], r["q"]]["question"]
                        kwargs = {"query": q, "max_bytes": budget, "detail": "compact"}
                        start = time.perf_counter()
                        result = pack.dispatch(
                            "memory_recall_transcript", dict(kwargs, source_limit=count)
                        )
                        elapsed = (time.perf_counter() - start) * 1000
                        predicted = [r["ids"][j] for j in ordering(r, selected["ranking"])]
                        expected = packet(sources, predicted, count, budget)
                        valid = len(result["packet"].encode()) <= budget and all(
                            c["revision"] == 1
                            and result["packet"][c["packet_start"] : c["packet_end"]]
                            == sources[c["event_id"]][: c["packet_end"] - c["packet_start"]]
                            for c in result["citations"]
                        )
                        if not valid:
                            raise AssertionError("Unverified or oversized packet")
                        receipts = {k: r[k] for k in ("source", "query", "article", "q")}
                        receipts.update(
                            ms=round(elapsed, 3),
                            parity=result["packet"] == expected,
                            hit=any(c["event_id"] == r["article"] for c in result["citations"]),
                            blob_bytes=int(storage["b"]),
                            indexed=int(storage["n"]),
                        )
                        if i % 16 == 0 or a.sample:
                            start = time.perf_counter()
                            control = pack.dispatch(
                                "memory_recall_transcript", dict(kwargs, max_bytes=2048)
                            )
                            receipts["control_ms"] = round((time.perf_counter() - start) * 1000, 3)
                            for name, obj in (("tokens", result), ("control_tokens", control)):
                                receipts[name] = len(
                                    tokenizer.encode(
                                        json.dumps(obj, ensure_ascii=False, separators=(",", ":")),
                                        add_special_tokens=False,
                                    ).ids
                                )
                        out.write(json.dumps(receipts) + "\n")
                    print(s, lang, len(sample), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(sys.argv[2])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("data", "cache", "tokens", "ranks", "selection", "snapshot", "output"):
            parser.add_argument("--" + name, required=True, type=Path)
        parser.add_argument("--encoder-python", type=Path)
        parser.add_argument("--sample", type=int)
        replay(parser.parse_args())
