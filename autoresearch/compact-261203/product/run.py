"""Build and freeze locally verified compact passages from admitted source histories."""

import argparse
import json
import math
import os
import tempfile
from collections import defaultdict
from datetime import timedelta
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

from candidate import recall_compact

from gluomem_bench.optimization import campaign, chrono_gluo, scale_native_bridge, unified_public
from gluomem_bench.optimization.chrono_reader import read_json, sha
from gluomem_bench.optimization.multitask_data import _turn_units

OUT = Path(__file__).resolve().parent
ARMS = {
    "native_character": (4096, True, "turn"),
    "compact_character": (4096, False, "compact"),
    "compact_native": (4096, True, "compact"),
    "native_character_2048": (2048, True, "turn"),
    "compact_native_2048": (2048, True, "compact"),
}


def fixture():
    samples, histories, native47, _, _ = scale_native_bridge.archive47()
    native44, _ = scale_native_bridge.archive44(histories["conv-44"])
    out = unified_public.OUT
    corpus = read_json(out / "inputs/holdout.json")
    digest44 = read_json(out / "freeze.json")["corpus_hash"]
    if sha(corpus) != digest44:
        raise ValueError("Frozen native source changed")
    previous = next(h for h in corpus["histories"] if h["id"] == "public-locomo")
    pages44 = [step for step in previous["steps"] if step["op"] == "write"]
    units47 = _turn_units(histories["conv-47"])
    pages, kept = unified_public.documents(units47, 256 * 1024)
    if len(kept) != len(units47):
        raise ValueError("Full source-first alternative would exceed the approved local projection")
    pages47 = [
        dict(
            op="write",
            source=f"p{i:04}",
            text=text,
            time=(unified_public.EPOCH + timedelta(minutes=i)).isoformat(),
        )
        for i, text in enumerate(pages)
    ]
    return (
        samples,
        {
            "conv-44": (pages44, native44, previous["steps"][-1]["time"], "public-locomo"),
            "conv-47": (
                pages47,
                native47,
                (unified_public.EPOCH + timedelta(minutes=len(pages47))).isoformat(),
                "public-locomo-alternative",
            ),
        },
        digest44,
    )


def assert_packet(text, budget, pages, corpus):
    if len(text.encode()) > budget:
        raise ValueError("Compact packet exceeds its fixed UTF-8 cap")
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("Source ["):
            pointer, _ = json.JSONDecoder().raw_decode(line.removeprefix("Source "))
            event, revision, message = pointer
            quote = json.loads(line.rsplit(" | ", 1)[1])
            if revision != 1 or message != event or quote not in pages[event]:
                raise ValueError("Native prefix contains an unadmitted quote")
        elif line not in corpus:
            raise ValueError("Compact excerpt does not occur in the admitted source")


def store_receipts(product, writes):
    receipts = []
    for step in writes:
        receipt = product.apply(step)
        receipts.append(
            dict(
                source=step["source"],
                text_sha=sha(step["text"]),
                row_id=receipt["source_event_row_id"],
            )
        )
    rows = product.client.db.fetchall(
        "SELECT id, event_id, payload_json, tenant_id, principal_id, namespace "
        "FROM source_events ORDER BY id"
    )
    actual = [
        (
            r["id"],
            r["event_id"],
            sha(json.loads(r["payload_json"])["messages"][0]["content"]),
            r["tenant_id"],
            r["principal_id"],
            r["namespace"],
        )
        for r in rows
    ]
    expected = [
        (r["row_id"], r["source"], r["text_sha"], *product.scope.as_tuple()) for r in receipts
    ]
    if actual != expected:
        raise ValueError("Persisted source receipts or scope differ from exact admission")
    return receipts


def run(destination):
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "packet-freeze.json").exists():
        raise ValueError("Choose a new output directory to preserve frozen packet receipts")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    samples, fixtures, frozen44 = fixture()
    cfg, encoder, extractors = chrono_gluo.build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    encoder._load()
    previous = read_json(OUT.parents[1] / "scale-261203/product-bridge/result.json")
    compare = {
        (row["id"], row["arm"]): row["packet_sha"] for row in previous["fixture_packet_receipts"]
    }
    result = {}
    output = []
    with tempfile.TemporaryDirectory(dir=destination) as work:
        for group, (writes, selected, ask_time, scope) in fixtures.items():
            pages = {s["source"]: s["text"] for s in writes}
            corpus = "".join(pages.values())
            with chrono_gluo.GluoHistory(
                Path(work) / f"{group}.mind", cfg, encoder, extractors, history_id=scope
            ) as product:
                receipts = store_receipts(product, writes)
                result[group] = dict(
                    scope=product.scope.as_dict(),
                    page_count=len(receipts),
                    source_bytes=len(corpus.encode()),
                    write_sha=sha(writes),
                    source_receipts=receipts,
                    exact_persisted_store=True,
                    explicit_admission_only=True,
                    questions=len(selected),
                )
                ids = tuple(r["row_id"] for r in receipts)
                matching = 0
                for ident in selected:
                    for arm, (budget, native, packing) in ARMS.items():
                        start = perf_counter()
                        lookup = (
                            partial(recall_compact, product.client)
                            if packing == "compact"
                            else product.client.recall_transcript_passages
                        )
                        text = lookup(
                            samples[ident].question,
                            scope=product.scope,
                            source_event_row_ids=ids,
                            join_pages=True,
                            include_native=native,
                            now_iso=ask_time,
                            max_bytes=budget,
                        )
                        ms = (perf_counter() - start) * 1000
                        assert_packet(text, budget, pages, corpus)
                        packet_hash = sha(text)
                        if group == "conv-44" and arm == "native_character":
                            if packet_hash != compare[ident, arm]:
                                raise ValueError(
                                    "Existing SDK control changed on exact same inputs"
                                )
                            matching += 1
                        output.append(
                            dict(
                                id=ident,
                                group=group,
                                arm=arm,
                                text=text,
                                latency_ms=ms,
                                budget=budget,
                                bytes=len(text.encode()),
                                packet_sha=packet_hash,
                            )
                        )
                if group == "conv-44":
                    result[group]["prior_sdk_exact"] = matching
                print(f"{group}: {len(selected)} verified questions", flush=True)
    expected_count = sum(data["questions"] for data in result.values()) * len(ARMS)
    if len(output) != expected_count:
        raise ValueError("Missing matched product packets")
    group_stats = defaultdict(list)
    for row in output:
        group_stats[f"{row['group']}/{row['arm']}"].append(row)
    stats = {}
    for arm, data in group_stats.items():
        elapsed = sorted(r["latency_ms"] for r in data)
        stats[arm] = dict(
            packets=len(data),
            nonempty=sum(bool(r["text"]) for r in data),
            median_bytes=median(r["bytes"] for r in data),
            median_ms=median(elapsed),
            p95_ms=elapsed[math.ceil(0.95 * len(elapsed)) - 1],
        )
    local = destination / "packets.local.jsonl"
    local.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output), encoding="utf8"
    )
    campaign.write_json(
        destination / "packet-freeze.json",
        dict(
            groups=result,
            arms={
                arm: dict(budget=budget, include_native=native, packing=policy)
                for arm, (budget, native, policy) in ARMS.items()
            },
            no_hosted_calls=True,
            conv44_original_corpus_sha=frozen44,
            all_packets_match_admitted_source_text=True,
            all_packets_within_cap=True,
            packet_receipts=[{k: v for k, v in row.items() if k != "text"} for row in output],
        ),
    )
    campaign.write_json(
        destination / "result.json", dict(stats=stats, total_packets=expected_count)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT / "replay-local")
    run(parser.parse_args().out)
