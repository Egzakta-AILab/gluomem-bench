"""Frozen transfer test over English XQuAD paragraphs and six question languages."""

import argparse
import gzip
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from v7_belebele import digest
from v7_focus_public import IndexedEncoder

REVISION = "7d30520c717524000f0d9d2f9c10a069acd9d285"
LANGUAGES = ("en", "de", "es", "ar", "hi", "zh")


def dataset(path):
    docs, gold, queries = {}, {}, {}
    with zipfile.ZipFile(path) as z:
        for lang in LANGUAGES:
            f = f"xquad-{REVISION}/xquad.{lang}.json"
            ds = json.loads(z.read(f))
            queries[lang] = {}
            for article in ds["data"]:
                for p in article["paragraphs"]:
                    if lang == "en":
                        source = p["context"]
                        eid = digest(source)
                        docs[eid] = source
                    for q in p["qas"]:
                        qid = q["id"]
                        queries[lang][qid] = q["question"]
                        if lang == "en":
                            spans = [
                                (a["answer_start"], a["answer_start"] + len(a["text"]))
                                for a in q["answers"]
                                if source[a["answer_start"] : a["answer_start"] + len(a["text"])]
                                == a["text"]
                            ]
                            if not spans:
                                raise ValueError(f"Invalid official span {qid}")
                            gold[qid] = (eid, spans)
            if len(queries[lang]) != 1190 or queries[lang].keys() != gold.keys():
                raise ValueError(f"Unexpected or unaligned questions {lang}")
    return docs, gold, queries


def encode(a, docs, queries):
    from gluomem.search.late_interaction import TopKMultiVectorEncoder

    enc = TopKMultiVectorEncoder(a.snapshot, dim=256, device="cuda", batch_size=16)
    means, tokens = {}, {}
    for role, texts in (
        ("doc", sorted(set(t.strip() for t in docs.values()))),
        ("query", sorted({q for panel in queries.values() for q in panel.values()})),
    ):
        for off in range(0, len(texts), 64):
            batch = texts[off : off + 64]
            vectors = enc.encode_documents(batch) if role == "doc" else enc.encode_queries(batch)
            for t, v in zip(batch, vectors, strict=True):
                k = role + digest(t)
                mean = v.mean_f16.astype(np.float32) if role == "doc" else v.mean(axis=0)
                means[k] = mean / max(float(np.linalg.norm(mean)), 1e-12)
                tokens[k] = (
                    np.frombuffer(v.to_bytes(), dtype=np.uint8)
                    if role == "doc"
                    else v.astype(np.float16)
                )
        print(role, len(texts), flush=True)
    np.savez(a.means, **means)
    np.savez(a.tokens, **tokens)


def replay(a, docs, gold, queries):
    from gluomem.client.sdk import EmbeddedMemoryClient
    from gluomem.config.app_config import load_config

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
    with np.load(a.means) as m, np.load(a.tokens) as t:
        enc = IndexedEncoder({k: m[k] for k in m.files}, {k: t[k] for k in t.files}, None)
    with (
        TemporaryDirectory() as scratch,
        EmbeddedMemoryClient.open(
            Path(scratch) / "corpus.mind", cfg=cfg, embedder=enc, reranker=None, extractors=None
        ) as client,
        gzip.open(a.output, "wt", encoding="utf-8") as out,
    ):
        for eid, txt in sorted(docs.items()):
            client.ingest_event(
                event_id=eid, source_ref=eid, source_type="document", kind="episode", content=txt
            )
        for lang, panel in queries.items():
            for qid, query in panel.items():
                eid, spans = gold[qid]
                row = dict(query=lang, q=qid, article=eid)
                for arm, limit in (("incumbent", None), ("focus", 1)):
                    r = client.recall_dual_loop(query, max_bytes=2048, source_limit=limit)
                    cites = r.citations
                    for c in cites:
                        if (
                            r.packet[c.packet_start : c.packet_end]
                            != docs[c.event_id][c.span_start : c.span_end]
                        ):
                            raise ValueError("Invalid packet citation")
                    row[arm] = dict(
                        top1=bool(cites) and cites[0].event_id == eid,
                        span=any(
                            c.event_id == eid and c.span_start <= lo and hi <= c.span_end
                            for c in cites
                            for lo, hi in spans
                        ),
                        bytes=r.bytes_used,
                    )
                out.write(json.dumps(row) + "\n")
            print(lang, len(panel), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["encode", "replay"])
    for n in ("archive", "means", "tokens", "snapshot", "output"):
        p.add_argument("--" + n, type=Path)
    a = p.parse_args()
    docs, gold, queries = dataset(a.archive)
    if a.stage == "encode":
        encode(a, docs, queries)
    else:
        replay(a, docs, gold, queries)
