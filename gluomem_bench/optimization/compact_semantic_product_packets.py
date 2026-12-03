"""Rebuild source-first LoCoMo scopes and benchmark the product semantic SDK locally."""

import importlib.util
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

from gluomem.search.sources import load_transcript_sources
from gluomem.storage.scope import MemoryScope
from gluomem.timeutil import now_utc_iso

from . import campaign, chrono_gluo, decision_reader
from . import compact_encoder as encoder
from . import compact_sdk_comparison as sdk
from . import compact_semantic_bridge as offline
from . import compact_semantic_product_live as output
from . import scale_native_replay as native
from .chrono_reader import read_json, rows, sha

OUT, PRIVATE = output.OUT, output.PRIVATE


def original_fixture():
    """Reuse exactly the source-first admission used by the settled product comparator."""
    location = sdk.SOURCE / "run.py"
    spec = importlib.util.spec_from_file_location("locomo_compact_fixture", location)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(location)
    fixture = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(location.parent))
    try:
        spec.loader.exec_module(fixture)
    finally:
        sys.path.pop(0)
    return fixture


def source_view(product, ids, writes):
    verified = load_transcript_sources(
        product.client.db.backend, ids, scope=product.scope, now_key=now_utc_iso(), complete=True
    )
    if set(verified) != set(ids):
        raise ValueError("SDK did not verify every admitted receipt")
    pages = {}
    for row_id, step in zip(ids, writes, strict=True):
        sources = verified[row_id]
        if len(sources) != 1:
            raise ValueError("Expected one complete source-first witness per admitted page")
        witness = sources[0]
        if (
            witness.event_id != step["source"]
            or witness.revision != 1
            or witness.verbatim_span != step["text"]
        ):
            raise ValueError("SDK verified source differs from the admitted current revision")
        pages[witness.event_id] = witness.verbatim_span
    return pages


def timed(call, *args, **kw):
    start = perf_counter()
    value = call(*args, **kw)
    return value, (perf_counter() - start) * 1000


def eligibility_probe(product, session):
    stamp = now_utc_iso()
    query = "Which port does the isolated witness verify?"
    needle = "CINNABAR_SENTINEL"
    event = {
        "op": "write",
        "source": "local-eligibility-probe",
        "time": stamp,
        "text": f"[2026-03-04] Probe: The isolated witness verifies port {needle}.",
    }
    receipt = product.apply(event)
    row_id = receipt["source_event_row_id"]
    call = product.client.recall_semantic_transcript
    options = {"semantic": session, "join_pages": True, "max_bytes": 2048}

    def read(ids, scope):
        return call(query, source_event_row_ids=ids, scope=scope, **options)

    if needle not in read((row_id,), product.scope):
        raise ValueError("Probe failed to verify the newly admitted witness")
    sibling = MemoryScope(
        product.scope.tenant_id, product.scope.principal_id, "isolated-probe-scope"
    )
    unadmitted = not read((), product.scope)
    foreign = not read((row_id,), sibling)
    product.apply({"op": "withdraw", "source": event["source"], "time": stamp})
    withdrawn = not read((row_id,), product.scope)
    if not all((unadmitted, foreign, withdrawn)):
        raise ValueError("Semantic projection crossed an eligibility boundary")
    return {
        "unadmitted_source_omitted": unadmitted,
        "cross_scope_source_omitted": foreign,
        "withdrawn_after_warm_cache_omitted": withdrawn,
    }


def prepare():
    from gluomem.search import semantic_transcript as product_api

    source_driver = original_fixture()
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    samples, sources, conv44_sha = source_driver.fixture()
    proof = read_json(sdk.SOURCE / "packet-freeze.json")
    raw_control_packets = {
        (row["id"], row["arm"]): row for row in rows(sdk.SOURCE / "packets.local.jsonl")
    }
    selected = read_json(encoder.OUT / "selection.json")
    if selected["winner"] != [1.0, 0.9, 0.4, 0]:
        raise ValueError("Original globally selected model settings differ")
    design = {
        "benchmark_source_sha": decision_reader.digest_file(Path(__file__)),
        "sdk_source_sha": decision_reader.digest_file(Path(product_api.__file__)),
        "verified_source_protocol_sha": sha(proof),
        "conv44_original_corpus_sha": conv44_sha,
        "offline_roles": {
            "query": "task: search result | query: ",
            "document": "title: none | text: ",
        },
        "encoder_revision": encoder.REVISION,
        "caps": output.ARMS,
        "weight_contract": {"2 KiB": [0.9, 0.1, 0.4], "4 KiB": [0.65, 0.35, 0.4]},
        "roster": offline.GROUPS,
        "source_contract": "fixed explicit source-first pages and verified scopes",
        "timing": (
            "cold projection + first query; interactive batch-one warm timing includes CPU and GPU"
        ),
        "comparison": (
            "previously scored fixed histories; no fitting or use of evaluation labels in retrieval"
        ),
    }
    sdk.frozen(OUT / "design.json", design)
    snapshot = (
        Path.home()
        / ".cache/huggingface/hub/models--google--embeddinggemma-2/snapshots"
        / encoder.REVISION
    )
    roles = design["offline_roles"]
    model = product_api.LocalTranscriptEncoder(
        snapshot,
        query_prefix=roles["query"],
        document_prefix=roles["document"],
        device="cuda",
        dtype="bfloat16",
        batch_size=16,
        max_length=1024,
    )
    _, model_load_ms = timed(model.load)
    cfg, incumbent, extractors = chrono_gluo.build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    _, native_model_load_ms = timed(incumbent._load)
    timings, proofs, records, benchmarking = {}, {}, [], []
    with tempfile.TemporaryDirectory(dir=PRIVATE) as work:
        for group, (writes, existing, ask_time, scope) in sources.items():
            session = product_api.SemanticTranscriptSearch(model)
            previous = proof["groups"][group]
            if len(existing) != offline.GROUPS[group] or sha(writes) != previous["write_sha"]:
                raise ValueError("Source-first admission differs from prior product replay")
            with chrono_gluo.GluoHistory(
                Path(work) / f"{group}.mind", cfg, incumbent, extractors, history_id=scope
            ) as product:
                receipts, ingest_ms = timed(source_driver.store_receipts, product, writes)
                if receipts != previous["source_receipts"]:
                    raise ValueError("Source event receipts changed")
                ids = tuple(r["row_id"] for r in receipts)
                pages = source_view(product, ids, writes)
                original = "".join(pages.values())
                semantic = product.client.recall_semantic_transcript
                options = dict(source_event_row_ids=ids, scope=product.scope, join_pages=True)
                first = samples[min(existing)].question
                cold, cold_ms = timed(semantic, first, semantic=session, max_bytes=2048, **options)
                source_driver.assert_packet(cold, 2048, pages, original)
                initial_cache = session.cache_info()
                control_stats = {}
                for ident in sorted(existing):
                    query = samples[ident].question
                    for arm, cap in output.ARMS.items():
                        text, elapsed = timed(
                            semantic, query, semantic=session, max_bytes=cap, **options
                        )
                        source_driver.assert_packet(text, cap, pages, original)
                        records.append(
                            dict(
                                group=group,
                                id=ident,
                                arm=arm,
                                bytes=len(text.encode()),
                                packet_sha=sha(text),
                                text=text,
                                lookup_latency_ms=elapsed,
                            )
                        )
                    for armor, (cap, native_prefix, packing) in source_driver.ARMS.items():
                        lookup = (
                            product.client.recall_transcript_passages
                            if packing == "turn"
                            else lambda q, **options: source_driver.recall_compact(
                                product.client, q, **options
                            )
                        )
                        text, elapsed = timed(
                            lookup,
                            query,
                            max_bytes=cap,
                            include_native=native_prefix,
                            now_iso=ask_time,
                            **options,
                        )
                        ref = raw_control_packets[ident, armor]
                        if sha(text) != ref["packet_sha"]:
                            raise ValueError(f"Rebuilt control differs {group}/{armor}")
                        control_stats.setdefault(armor, []).append(elapsed)
                        benchmarking.append(
                            dict(
                                group=group,
                                id=ident,
                                arm=armor,
                                lookup_latency_ms=elapsed,
                                packet_sha=sha(text),
                            )
                        )
                timings[group] = dict(
                    source_ingest_ms=ingest_ms,
                    cold_projection_and_first_query_ms=cold_ms,
                    cache_after_build=initial_cache,
                    cache_after_warm=session.cache_info(),
                    control_p95_ms={arm: native.p95(vals) for arm, vals in control_stats.items()},
                )
                proofs[group] = dict(
                    scope=product.scope.as_dict(),
                    page_count=len(ids),
                    receipt_sha=sha(receipts),
                    source_sha=sha(original),
                    lifecycle_probe=eligibility_probe(product, session),
                )
            print("verified SDK packets", group, len(existing), flush=True)
    for group, report in timings.items():
        report["semantic_warm"] = {}
        for arm in output.ARMS:
            times = [
                r["lookup_latency_ms"] for r in records if r["group"] == group and r["arm"] == arm
            ]
            report["semantic_warm"][arm] = dict(p50_ms=median(times), p95_ms=native.p95(times))
    campaign.write_json(PRIVATE / "packets.json", records)
    campaign.write_json(OUT / "control-latencies.json", benchmarking)
    campaign.write_json(
        OUT / "local-cost.json",
        {
            "encoder_cold_model_load_ms": model_load_ms,
            "native_encoder_model_load_ms": native_model_load_ms,
            "groups": timings,
        },
    )
    sdk.frozen(
        OUT / "packet-freeze.json",
        {
            "design_sha": sha(design),
            "packet_hash": sha(records),
            "all_witnesses_eligible": True,
            "source_first": proofs,
            "rows": len(records),
            "source_reconstruction": read_json(offline.OUT / "reconstruction.json"),
        },
    )


if __name__ == "__main__":
    prepare()
