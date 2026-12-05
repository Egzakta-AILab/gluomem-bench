"""Evaluate nested witness packets through embedded GluoMem against the same fixed shortlist."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import load_config
from v7_belebele import LANGS, digest, load
from v7_broad_gate import read
from v7_focus import articles
from v7_focus_public import IndexedEncoder
from v7_focus_xquad import dataset

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tmp/v7-belebele"
OUTPUT = ROOT / "tmp/v7-broad"


def panels(name):
    if name == "xquad":
        docs, gold, questions = dataset(DATA / "xquad.zip")
        native = {(r["query"], r["q"]): r for r in read(DATA / "focus_xquad.jsonl.gz")}
        rows = []
        for lang, panel in questions.items():
            for qid, q in panel.items():
                eid, spans = gold[qid]
                r = native[lang, qid]
                rows.append(
                    dict(
                        group=eid,
                        id=f"{lang}/{qid}",
                        task=lang,
                        question=q,
                        gold_source=eid,
                        spans=spans,
                        previous_one=r["focus"]["span"],
                        native=dict(hit=r["incumbent"]["span"], bytes=r["incumbent"]["bytes"]),
                    )
                )
        yield docs, rows, "xquad_means.npz", "xquad_tokens.npz"
        return
    data = load(DATA)
    links, dev, chosen = articles(data)
    old = list(read(DATA / "verified_final.jsonl"))
    previous = {
        (r["source"], r["query"], r["article"], r["q"]): r
        for r in read(DATA / "focus_public.jsonl.gz")
    }
    for lang in LANGS[:2]:
        docs = {digest(link): r["flores_passage"].strip() for (link, _), r in data[lang].items()}
        rows = []
        for r in old:
            if r["source"] != lang:
                continue
            eid, qnum, qlang = r["article"], r["q"], r["query"]
            item = data[qlang][links[eid], qnum]
            ident = f"{lang}/{qlang}/{eid}/{qnum}"
            row = dict(
                group=eid,
                id=ident,
                task=qlang + "/" + lang,
                question=item["question"],
                gold_source=eid,
                spans=None,
                previous_one=previous[lang, qlang, eid, qnum]["hit"],
                native=dict(hit=r["hit"], bytes=r["bytes"]),
            )
            if eid not in dev and chosen[eid] == qnum:
                row.update(
                    choices=[item[f"mc_answer{i}"] for i in range(1, 5)],
                    gold_answer=str(item["correct_answer_num"]),
                )
            rows.append(row)
        yield docs, rows, "topk.npz", "focus_tokens.npz"


def run(name):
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
    with gzip.open(OUTPUT / f"{name}.jsonl.gz", "wt", encoding="utf-8") as out:
        for docs, rows, means, tokens in panels(name):
            with np.load(DATA / means) as m, np.load(DATA / tokens) as t:
                enc = IndexedEncoder({k: m[k] for k in m.files}, {k: t[k] for k in t.files}, None)
            with (
                TemporaryDirectory() as scratch,
                EmbeddedMemoryClient.open(
                    Path(scratch) / "panel.mind",
                    cfg=cfg,
                    embedder=enc,
                    extractors=None,
                    reranker=None,
                ) as client,
            ):
                # Preserve original insertion order to reproduce hybrid tie breaking.
                ids = (
                    sorted(docs)
                    if name == "xquad"
                    else sorted(docs, key=articles(load(DATA))[0].get)
                )
                for eid in ids:
                    client.ingest_event(
                        event_id=eid,
                        source_ref=eid,
                        source_type="document",
                        kind="episode",
                        content=docs[eid],
                    )
                for i, row in enumerate(rows):
                    q = row["question"]
                    result = client.recall_dual_loop(q, source_limit=32, max_bytes=2048)
                    arms = {}
                    packets = {}
                    for label, n in (("one", 1), ("two", 2), ("wide", 32)):
                        cited = result.citations[:n]
                        packet = result.packet[: cited[-1].packet_end] if cited else ""
                        for c in cited:
                            assert (
                                packet[c.packet_start : c.packet_end]
                                == docs[c.event_id][c.span_start : c.span_end]
                            )
                        if i % 64 == 0:
                            assert (
                                client.recall_dual_loop(q, source_limit=n, max_bytes=2048).packet
                                == packet
                            )
                        hit = any(
                            c.event_id == row["gold_source"]
                            and (
                                row["spans"] is None
                                or any(
                                    c.span_start <= lo and hi <= c.span_end
                                    for lo, hi in row["spans"]
                                )
                            )
                            for c in cited
                        )
                        arms[label] = dict(hit=hit, bytes=len(packet.encode()))
                        packets[label] = packet
                    if arms["one"]["hit"] != row.pop("previous_one"):
                        raise ValueError("First-witness replay differs from prior SDK result")
                    if "choices" in row:
                        row["packets"] = packets
                    del row["spans"], row["gold_source"]
                    out.write(json.dumps(dict(family=name, arms=arms, **row)) + "\n")
                print(name, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["xquad", "belebele"])
    run(parser.parse_args().family)
