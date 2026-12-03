"""Acquire native Cognee packets for approved public histories using batch add/cognify."""

import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from itertools import groupby
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "inputs/holdout.json"
RUN = "dec03-unified-public-cognee"
CAP = 3_750_000
from gluomem_bench.bench.cognee_campaign import verify_native_coverage
from gluomem_bench.bench.cognee_graph import CogneeGraphEvidenceBackend
from gluomem_bench.bench.comparison_backends import CogneeSettings, Evidence

_shared_spec = spec_from_file_location("_synthetic_cognee", HERE.parents[1] / "cognee/acquire.py")
_shared = module_from_spec(_shared_spec)
_shared_spec.loader.exec_module(_shared)
Gateway, ledger_for, prior, summarize = _shared.Gateway, _shared.ledger_for, _shared.prior, _shared.summarize


async def launch_batch_worker(*args, **kwargs):
    if len(args) >= 5 and args[4] == "--graph-worker":
        assert Path(args[3]).name == "cognee_graph.py"
        args = (*args[:3], str(prior.ADAPTERS / "capacity-worker/cognee_graph.py"), *args[4:])
    return await prior.NATIVE_SPAWN(*args, **kwargs)


def input_document(step):
    return Evidence(step["source"], step["text"], {"source": step["source"], "event_time": step["time"]})


async def replay(history, gateway, out):
    dataset = "history-" + history["id"].lower().replace("_", "-")
    settings = CogneeSettings(
        str(prior.COG), out / "native", dataset, gateway.url, "native-deepseek", gateway.key,
        gateway.url, gateway.encoder.fingerprint.model, 384, gateway.key,
        max_completion_tokens=prior.MAX_OUTPUT, chunk_size=254, timeout_seconds=7200,
        request_timeout_seconds=90, native_llm_timeout_seconds=90,
    )
    backend = CogneeGraphEvidenceBackend(settings)
    expected = []
    try:
        for op, group in groupby(history["steps"], lambda step: step["op"]):
            steps = list(group)
            if op == "write":
                docs = [input_document(step) for step in steps]
                gateway.phase = "write"
                gateway.case = f"{history['id']}:batch:{len(expected)}"
                started = time.monotonic()
                await backend.add(docs)
                latency_ms = (time.monotonic() - started) * 1000
                expected.extend(docs)
                coverage = verify_native_coverage(settings.root, dataset=dataset, expected=expected)
                prior.p.append(out / "batches.jsonl", {
                    "op": "write", "status": "ok", "batch": gateway.case,
                    "latency_ms": latency_ms, "page_count": len(docs),
                    "pages": [{"id": doc.id, "submitted_sha256": hashlib.sha256(doc.text.encode()).hexdigest()}
                              for doc in docs],
                    "verified_native_data_count": coverage["native_data_count"],
                    "verified_input_count": coverage["input_count"],
                    "input_receipt_sha256": coverage["inputs_sha256"],
                })
                continue
            for step in steps:
                started = prior.step_scope(gateway, history["id"], step)
                try:
                    hits = await backend.search(step["query"], top_k=10) if expected else []
                    prior.packet("cognee", step, started, units=[hit.text for hit in hits])
                except Exception as exc:
                    prior.packet("cognee", step, started, exc=exc)
    finally:
        await backend.close()


def acquire_history(history, ledger, key):
    out = HERE / "cognee" / history["id"]
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        print(history["id"], "already started; preserving existing receipts", flush=True)
        return
    started = time.monotonic()
    encoder = prior.p.make_embedder(prior.p.config())
    result = {"status": "completed"}
    with prior.ReaderClient(headers={"Authorization": "Bearer " + key}, timeout=90, follow_redirects=False) as client:
        gateway = Gateway(client, encoder, ledger, "cognee", out)
        try:
            asyncio.run(replay(history, gateway, out))
        except Exception as exc:
            result.update(status="failed", error=type(exc).__name__, reason=str(exc)[:260],
                          native=getattr(exc, "native_diagnostic", None))
        finally:
            gateway.server.shutdown()
            gateway.server.server_close()
    result.update(seconds=time.monotonic() - started, provider_requests=gateway.requests,
                  native_store_bytes=sum(p.stat().st_size for p in (out / "native").rglob("*") if p.is_file()))
    prior.p.dump(out / "result.json", result)
    print(history["id"], result["status"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    mode.add_argument("--approved-sha256")
    args = parser.parse_args()
    corpus_bytes = CORPUS.read_bytes()
    digest = hashlib.sha256(corpus_bytes).hexdigest()
    if args.approved_sha256 and args.approved_sha256 != digest:
        parser.error("Approved input digest differs from the public corpus")
    histories = json.loads(corpus_bytes)["histories"]
    expected_pages = {}
    expected_requests = set()
    for history in histories:
        scope = history["id"]
        assert scope and scope not in expected_pages and scope.isascii()
        assert scope.replace("-", "").replace("_", "").isalnum()
        pages = set()
        for step in history["steps"]:
            if step["op"] == "write":
                assert step["source"] not in pages
                pages.add(step["source"])
            else:
                assert step["op"] == "ask" and step["id"] not in expected_requests
                expected_requests.add(step["id"])
        expected_pages[scope] = len(pages)
    print(digest, expected_pages, len(expected_requests), "requests", flush=True)
    if args.check:
        return
    prior.OUT = HERE / "runtime"
    prior.OUT.mkdir(exist_ok=True)
    ledger = ledger_for(CORPUS, RUN, CAP)
    if args.approved_sha256:
        key = os.environ.pop("OPENROUTER_API_KEY", None) or prior.p.dotenv_values(prior.WORK.parent / ".env.local")["OPENROUTER_API_KEY"]
        os.environ.update(HF_HUB_CACHE=str(prior.ADAPTERS / "tokenizer-cache"), TRANSFORMERS_OFFLINE="1")
        with patch.object(asyncio, "create_subprocess_exec", launch_batch_worker), ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(acquire_history, history, ledger, key) for history in histories]
            for future in futures:
                future.result()
    summarize(histories, ledger, HERE, batched=True)
    audit = {}
    for scope, pages in expected_pages.items():
        out = HERE / "cognee" / scope
        batches = [json.loads(line) for line in (out / "batches.jsonl").read_text(encoding="utf-8").splitlines()] if (out / "batches.jsonl").exists() else []
        recovered = (out / "recovered-result.json").exists()
        readback = json.loads((out / "readback/admission.json").read_bytes()) if recovered else None
        original = json.loads((out / "result.json").read_bytes()) if (out / "result.json").exists() else {}
        audit[scope] = {
            "expected_pages": pages,
            "first_attempt_status": original.get("status"),
            "final_status": "recovered" if recovered else original.get("status"),
            "verified_pages": readback["verified_input_count"] if readback else sum(batch["page_count"] for batch in batches),
            "batched_write_latency_ms": sum(batch["latency_ms"] for batch in batches) if batches else None,
            "batches": batches,
            "readback_admission": readback,
        }
    prior.p.dump(HERE / "ingestion-audit.json", {"corpus_sha256": digest, "histories": audit})
    measurement_path = HERE / "measurement.json"
    measurement = json.loads(measurement_path.read_bytes())
    measurement.update({
        "native_verified_pages": sum(item["verified_pages"] for item in audit.values()),
        "first_attempt_status": Counter(item["first_attempt_status"] or "pending" for item in audit.values()),
        "final_status": Counter(item["final_status"] or "pending" for item in audit.values()),
        "write_latency_scope": "Only admitted batch RPCs have exact batched write timings. Reviewed readbacks have separate attempt wall times in family measurements.",
    })
    prior.p.dump(measurement_path, measurement)


if __name__ == "__main__":
    main()
