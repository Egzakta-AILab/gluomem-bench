"""Ablate the encoder from product semantic ranking on the fixed LoCoMo bridge."""

import argparse
import tempfile
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
from gluomem.config.app_config import load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.llm import NullExtractors
from gluomem.search import semantic_transcript
from gluomem.search.sources import load_transcript_sources
from gluomem.search.transcript import _projection_segments, _validate_request
from gluomem.search.transcript_index import _read_snapshot
from gluomem.timeutil import now_utc_iso

from . import campaign, chrono_gluo, decision_reader
from . import compact_sdk_comparison as sdk
from . import compact_semantic_product_live as hosted
from . import compact_semantic_product_packets as local
from . import scale_native_bridge as bridge
from . import scale_native_replay as native
from .chrono_reader import read_json, sha

OUT = sdk.OUT.parent / "lexical-adjacent"
PRIVATE = hosted.PRIVATE.parent / "compact-lexical-adjacent"
RUN = "dec03-compact-lexical-adjacent-v1"
CAP = 250_000
ARMS = {"lexical_adjacent_2048": 2048, "lexical_adjacent_4096": 4096}


def pack(units, neighbors, lexical, budget):
    """Use the SDK's stable whole-unit packing with lexical scores only."""
    adjusted = lexical.copy()
    adjusted[1:] += semantic_transcript._ADJACENT_WEIGHT * lexical[:-1] * neighbors
    adjusted[:-1] += semantic_transcript._ADJACENT_WEIGHT * lexical[1:] * neighbors
    chosen = []
    for index in np.argsort(-adjusted, kind="stable"):
        if adjusted[index] <= 0:
            break
        size = len(units[index].encode()) + 1
        if size <= budget:
            chosen.append(index)
            budget -= size
    return "".join(f"{units[index]}\n" for index in sorted(chosen))


def retrieve(product, query, ids, budget, scope):
    """Verify the same source projection, without opening an encoder or vector index."""
    _validate_request(ids, budget)
    backend = product.client.db.backend
    with _read_snapshot(backend):
        sources = load_transcript_sources(
            backend, ids, scope=scope, now_key=now_utc_iso(), complete=True
        )
        segments = tuple(_projection_segments(ids, sources, join_pages=True))
    units, adjacent = semantic_transcript._units_and_neighbors(segments)
    if not units or not query.strip():
        return ""
    if len(units) > semantic_transcript.MAX_SEMANTIC_UNITS:
        raise ValueError("Verified projection exceeds the corresponding product unit limit")
    return pack(units, adjacent, semantic_transcript._lexical(query, units), budget)


def freeze_design():
    OUT.mkdir(parents=True, exist_ok=True)
    product = hosted.OUT
    design = {
        "role": "answer-level encoder ablation after the earlier two-history evaluation",
        "implementation": decision_reader.digest_file(Path(__file__)),
        "product_ranker": decision_reader.digest_file(Path(semantic_transcript.__file__)),
        "frozen_product_source": sha(read_json(product / "packet-freeze.json")),
        "frozen_product_outcomes": sha(read_json(product / "results.json")),
        "frozen_bridge_outcomes": sha(read_json(hosted.semantic.OUT / "results.json")),
        "approved_roster": hosted.semantic.GROUPS,
        "ranking": (
            "only max-normalized word BM25 with 0.4 adjacent boost inside verified date segment"
        ),
        "pack": "stable source order, UTF-8 whole-unit caps, no embeddings or tuning",
        "arms": ARMS,
        "reader": campaign.STUDENT,
        "collection": "deny",
        "cap": CAP,
        "scope": "same two fixed source-first histories, prior outcomes known",
    }
    sdk.frozen(OUT / "design.json", design)
    return design


def prepare():
    design = freeze_design()
    source_driver = local.original_fixture()
    samples, histories, original = source_driver.fixture()
    product_proof = read_json(sdk.SOURCE / "packet-freeze.json")
    if original != product_proof["conv44_original_corpus_sha"]:
        raise ValueError("Source-first fixture differs from archived original")
    cfg = load_config(
        overrides={
            "write.source_first": True,
            "write.cognify.enabled": False,
            "write.extraction_backend": "none",
            "components.allow_fake": True,
            "dspy.model": "deepseek-flash",
        }
    )
    PRIVATE.mkdir(parents=True, exist_ok=True)
    records, proofs, timings = [], {}, {}
    with tempfile.TemporaryDirectory(dir=PRIVATE) as work:
        for group, (writes, roster, _, scope) in histories.items():
            with chrono_gluo.GluoHistory(
                Path(work) / f"{group}.mind",
                cfg,
                MockEmbedder(),
                NullExtractors(),
                history_id=scope,
            ) as product:
                receipts, ingest_ms = local.timed(source_driver.store_receipts, product, writes)
                if receipts != product_proof["groups"][group]["source_receipts"]:
                    raise ValueError("Lexical ablation source IDs or page receipts differ")
                if len(roster) != hosted.semantic.GROUPS[group]:
                    raise ValueError("Unexpected fixed-case roster")
                ids = tuple(r["row_id"] for r in receipts)
                pages = local.source_view(product, ids, writes)
                corpus = "".join(pages.values())
                first = samples[min(roster)].question
                _, cold_ms = local.timed(retrieve, product, first, ids, 2048, product.scope)
                for ident in sorted(roster):
                    for arm, budget in ARMS.items():
                        packet, ms = local.timed(
                            retrieve, product, samples[ident].question, ids, budget, product.scope
                        )
                        source_driver.assert_packet(packet, budget, pages, corpus)
                        records.append(
                            dict(
                                id=ident,
                                group=group,
                                arm=arm,
                                text=packet,
                                bytes=len(packet.encode()),
                                packet_sha=sha(packet),
                                lookup_latency_ms=ms,
                            )
                        )
                timings[group] = {
                    "rebuild_source_ms": ingest_ms,
                    "first_verified_lookup_ms": cold_ms,
                }
                proofs[group] = {
                    "scope": product.scope.as_dict(),
                    "pages": len(ids),
                    "receipt_sha": sha(receipts),
                    "source_sha": sha(corpus),
                }
    for group, stats in timings.items():
        for arm in ARMS:
            values = [
                r["lookup_latency_ms"] for r in records if r["group"] == group and r["arm"] == arm
            ]
            stats[arm] = {"p50_ms": median(values), "p95_ms": native.p95(values)}
    campaign.write_json(PRIVATE / "packets.json", records)
    campaign.write_json(OUT / "local-cost.json", timings)
    campaign.write_json(
        OUT / "control-latencies.json", read_json(hosted.OUT / "control-latencies.json")
    )
    sdk.frozen(
        OUT / "packet-freeze.json",
        {
            "design_sha": sha(design),
            "packet_hash": sha(records),
            "source_first": proofs,
            "all_witnesses_eligible": True,
            "rows": len(records),
        },
    )


def product_controls(path, reuse, traces, controls):
    """Add the published product arm as a scored comparison with equal CPU timing semantics."""
    report = read_json(path / "results.json")
    dispatch = read_json(path / "dispatch.json")
    if report["dispatch_sha"] != sha(dispatch) or report["receipt_audit"]["settled_readers"] != 90:
        raise ValueError("Unverified product semantic comparison")
    admitted = {(r["id"], r["arm"]): r for r in dispatch["entries"]}
    for row in read_json(path / "scores.json"):
        if row["arm"] not in HOSTED_SEMANTIC_ARMS:
            continue
        item = admitted[row["id"], row["arm"]]
        if row["reader_sha"] != item["reader_sha"] or row["packet_sha"] != item["packet_sha"]:
            raise ValueError("Product control differs from its frozen payload")
        traces[item["request"]] = ({"score": row["score"]}, row["receipts"])
        if row["score"] is not None:
            reuse.setdefault((row["id"], row["reader_sha"]), row["request"])
        controls[item["group"]].append(item)


HOSTED_SEMANTIC_ARMS = tuple(hosted.ARMS)


def run(phase):
    design = freeze_design()
    if read_json(OUT / "packet-freeze.json")["design_sha"] != sha(design):
        raise ValueError("Frozen lexical ranking or source contract changed")
    product_path = hosted.OUT
    add_bridge = hosted.offline_bridge_controls

    def load_controls(roster, reuse, traces, controls):
        add_bridge(roster, reuse, traces, controls)
        product_controls(product_path, reuse, traces, controls)

    with patch.multiple(
        hosted,
        OUT=OUT,
        PRIVATE=PRIVATE,
        RUN=RUN,
        CAP=CAP,
        ARMS=ARMS,
        offline_bridge_controls=load_controls,
    ):
        plan, jobs, traces, controls = hosted.freeze_dispatch()
        native.OUT, native.RUN, native.CAP = OUT, RUN, CAP
        bridge.RUN = RUN
        if phase == "live" and jobs:
            try:
                native.acquire(plan, jobs)
            finally:
                campaign.write_json(
                    OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
                )
        hosted.summarize(plan, jobs, traces, controls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "live", "report"))
    phase = parser.parse_args().phase
    prepare() if phase == "prepare" else run(phase)
