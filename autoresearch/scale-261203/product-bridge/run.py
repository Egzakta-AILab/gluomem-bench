"""Replay embedded transcript passages on the frozen admitted conv-44 pages."""

import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

from gluomem_bench.optimization import campaign, chrono_gluo, unified_public
from gluomem_bench.optimization import scale_native_bridge as bridge
from gluomem_bench.optimization import scaled_rank as rank
from gluomem_bench.optimization.chrono_reader import read_json, sha
from gluomem_bench.optimization.multitask_data import _turn_units

OUT = Path(__file__).resolve().parent


def stats(values):
    ordered = sorted(values)
    return dict(p50=median(ordered), p95=ordered[math.ceil(0.95 * len(ordered)) - 1])


def validate_packet(text, pages, corpus):
    if len(text.encode()) > 4096:
        raise ValueError("Product packet exceeds the evidence cap")
    native, passages = [], []
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("Source ["):
            pointer, _tail = json.JSONDecoder().raw_decode(line.removeprefix("Source "))
            event, revision, message = pointer
            quote = json.loads(line.rsplit(" | ", 1)[1])
            if revision != 1 or message != event or quote not in pages[event]:
                raise ValueError("Native packet source is outside the admitted page")
            native.append(line)
        else:
            if line not in corpus:
                raise ValueError("Product passage has no exact admitted text")
            passages.append(line)
    return len(native), len(passages)


def run():
    corpus = read_json(unified_public.OUT / "inputs/holdout.json")
    original = read_json(unified_public.OUT / "freeze.json")
    if sha(corpus) != original["corpus_hash"]:
        raise ValueError("Original admitted corpus changed")
    history = next(h for h in corpus["histories"] if h["id"] == "public-locomo")
    writes = [s for s in history["steps"] if s["op"] == "write"]
    pages = {s["source"]: s["text"] for s in writes}
    if len(writes) != 54 or len(pages) != 54:
        raise ValueError("Unexpected conv-44 page roster")
    samples, histories, _, _, _ = bridge.archive47()
    prior, _ = bridge.archive44(histories["conv-44"])
    frozen = {
        (r["id"], r["arm"]): r["packet_sha"]
        for r in read_json(bridge.OUT / "freeze.json")["entries"]
        if r["group"] == "conv-44"
    }
    expected = {}
    context = rank._History.build(rank._dated(_turn_units(histories["conv-44"])))
    ranking = rank._rank_group(context, tuple(samples[i].question for i in prior), ("char",))
    for ident, product in prior.items():
        hits = ranking[samples[ident].question]["char"]
        char, _ = bridge.char_pack(context, hits, 4096)
        prefix = bridge.prefix(product["gluomem"])
        suffix, _ = bridge.char_pack(
            context,
            hits,
            4096 - len(prefix.encode()) - bool(prefix),
            excluded=set(prefix.splitlines()),
        )
        expected[ident] = {
            "source_character": ("char_density", char),
            "native_character": ("native_char_fusion", "\n".join(x for x in (prefix, suffix) if x)),
            "native": ("gluomem", product["gluomem"]),
        }
        for arm, text in expected[ident].values():
            if sha(text) != frozen[ident, arm]:
                raise ValueError("Reconstructed benchmark reference differs from frozen packet")

    config, encoder, extractors = chrono_gluo.build_runtime("none")
    config = config.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    encoder._load()
    output = []
    page_receipts = []
    with (
        tempfile.TemporaryDirectory(dir=OUT) as work,
        chrono_gluo.GluoHistory(
            Path(work) / "conv-44.mind",
            config,
            encoder,
            extractors,
            history_id="public-locomo",
        ) as product,
    ):
        for step in writes:
            receipt = product.apply(step)
            page_receipts.append(
                dict(
                    source=step["source"],
                    row_id=receipt["source_event_row_id"],
                    text_sha=sha(step["text"]),
                )
            )
        ids = tuple(r["row_id"] for r in page_receipts)
        scope = product.scope
        stored = product.client.db.fetchall(
            "SELECT id, event_id, payload_json FROM source_events "
            "WHERE tenant_id=? AND principal_id=? AND namespace=? ORDER BY id",
            scope.as_tuple(),
        )
        actual = [
            (r["id"], r["event_id"], json.loads(r["payload_json"])["messages"][0]["content"])
            for r in stored
        ]
        if actual != [(r["row_id"], r["source"], pages[r["source"]]) for r in page_receipts]:
            raise ValueError("Native store differs from the explicit page admission")
        ask_time = history["steps"][-1]["time"]
        for ident, conditions in expected.items():
            question = samples[ident].question
            for arm, (_, reference) in conditions.items():
                start = perf_counter()
                if arm == "native":
                    text = chrono_gluo.pack_evidence(
                        product.retrieve(
                            dict(id=ident, query=question, fields=[], time=ask_time),
                        )
                    )
                else:
                    text = product.client.recall_transcript_passages(
                        question,
                        source_event_row_ids=ids,
                        scope=scope,
                        join_pages=True,
                        include_native=arm == "native_character",
                        now_iso=ask_time,
                    )
                ms = (perf_counter() - start) * 1000
                native, source = validate_packet(text, pages, "".join(pages.values()))
                matched = set(reference.splitlines()) & set(text.splitlines())
                union = set(reference.splitlines()) | set(text.splitlines())
                output.append(
                    dict(
                        id=ident,
                        arm=arm,
                        text=text,
                        latency_ms=ms,
                        packet_sha=sha(text),
                        reference_sha=sha(reference),
                        bytes=len(text.encode()),
                        exact=text == reference,
                        line_jaccard=len(matched) / len(union) if union else 1,
                        native_lines=native,
                        source_lines=source,
                    )
                )

    grouped = defaultdict(list)
    for row in output:
        grouped[row["arm"]].append(row)
    if len(output) != 144 or any(len(data) != 48 for data in grouped.values()):
        raise ValueError("Incomplete product replay")
    by_arm = {
        arm: dict(
            n=len(data),
            exact=sum(r["exact"] for r in data),
            ms=stats([r["latency_ms"] for r in data]),
            byte_size=stats([r["bytes"] for r in data]),
            mean_line_jaccard=fmean(r["line_jaccard"] for r in data),
            nonempty=sum(bool(r["text"]) for r in data),
            mixed=sum(bool(r["native_lines"] and r["source_lines"]) for r in data),
            native_line_count=sum(r["native_lines"] for r in data),
            source_line_count=sum(r["source_lines"] for r in data),
        )
        for arm, data in grouped.items()
    }
    (OUT / "packets.local.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in output), encoding="utf-8"
    )
    campaign.write_json(
        OUT / "result.json",
        dict(
            benchmark="locomo",
            history="conv-44",
            source_receipts=page_receipts,
            source_scope=scope.as_dict(),
            corpus_sha=original["corpus_hash"],
            exact_admitted_pages=len(page_receipts),
            stored_source_rows=len(stored),
            no_hosted_calls=True,
            all_packets_within_byte_cap=True,
            all_packet_lines_verified_against_admitted_input=True,
            by_arm=by_arm,
            fixture_packet_receipts=[
                {k: v for k, v in row.items() if k != "text"} for row in output
            ],
        ),
    )
    print(json.dumps(by_arm))


if __name__ == "__main__":
    run()
