"""Read an exactly verified completed store after a reviewed warning-only rejection."""

import argparse
import asyncio
from dataclasses import asdict
import hashlib
from itertools import groupby
import json
import os
import sys
import time
from types import SimpleNamespace

from acquire import CORPUS, HERE, input_document, prior, verify_native_coverage
from gluomem_bench.bench.cognee_graph import graph_context_evidence
from gluomem_bench.bench.comparison_backends import CogneeSettings


REVIEWED = {
    ("113e3b5109fc6f5eba48f8afd7512a4cb622921a4b9e92ef5a943982c7911ab0", 102):
        "Cognee paced extraction after inferred rate limiting",
    ("4679592140a66a2692b2e070ac0e9076c6cc6093effe073bada55497ac1e2f5f", 64):
        "Tenacity logged a native retry before backoff",
    ("ef47052163e55ebbbc8ac2889e52c732c8c23be56560407c2bb695146f8bc2f4", 201):
        "Cognee dropped an invalid timestamp edge",
    ("a1c76e12eb302149f3f2c40172b86cdb83d048cebc732596d8ada638a389a066", 56):
        "Cognee ignored a duplicate node ID",
}


class LookupGateway(prior.Gateway):
    def handle(self, path, body):
        if path != "/v1/embeddings":
            raise ValueError("Readback permits only local embedding calls")
        return super().handle(path, body)


def review(path):
    value = json.loads(path.read_bytes())
    assert value["connections"]["denied"] == 0
    warnings = []
    for row in value["events"]:
        if row["category"] == "native_failure":
            assert row["diagnostic"]["stage"] == "diagnostic_admission"
            continue
        assert row["category"] == "structured_warning"
        origin = row["origin"]
        warning = REVIEWED[origin["source_sha256"], origin["line"]]
        warnings.append({**origin, "review": warning})
    assert warnings
    return warnings


async def search(settings, history, out):
    env = {key: value for key, value in os.environ.items() if key.upper() in {
        "PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE",
        "LOCALAPPDATA", "APPDATA", "SSL_CERT_FILE", "HF_HUB_CACHE",
    }}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    with (out / "native.log").open("w", encoding="utf-8") as log:
        worker = await asyncio.create_subprocess_exec(
            str(prior.COG), "-B", "-I", str(prior.ADAPTERS / "capacity-worker/cognee_graph.py"),
            "--graph-worker", cwd=out, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=log, limit=sys.maxsize,
        )

        async def rpc(op, **payload):
            request = {"operation": op, **payload}
            worker.stdin.write((json.dumps(request) + "\n").encode())
            await worker.stdin.drain()
            raw = await asyncio.wait_for(worker.stdout.readline(), 120)
            if not raw:
                raise RuntimeError("Native readback worker ended before replying")
            value = json.loads(raw)
            if not value["ok"]:
                raise RuntimeError(str(value.get("diagnostic")))
            return value["result"]

        try:
            await rpc("init", settings={**asdict(settings), "root": str(settings.root)})
            for step in history["steps"]:
                if step["op"] != "ask":
                    continue
                started = time.monotonic()
                try:
                    raw = await rpc("search", query=step["query"], top_k=10)
                    units = [hit.text for hit in graph_context_evidence(raw, dataset=settings.dataset)]
                    prior.packet("cognee", step, started, units=units)
                except Exception as exc:
                    prior.packet("cognee", step, started, exc=exc)
            await rpc("close")
            await asyncio.wait_for(worker.wait(), 10)
        finally:
            if worker.returncode is None:
                worker.kill()
                await worker.wait()


def main(scope):
    history = next(item for item in json.loads(CORPUS.read_bytes())["histories"] if item["id"] == scope)
    if [op for op, _ in groupby(history["steps"], lambda step: step["op"])] != ["write", "ask"]:
        raise ValueError("Only public write-then-search histories support terminal readback")
    out = HERE / "cognee" / scope
    root = out / "native"
    result = json.loads((out / "result.json").read_bytes())
    assert result["status"] == "failed" and result["native"]["stage"] == "diagnostic_admission"
    dataset = "history-" + scope.lower().replace("_", "-")
    expected = [input_document(step) for step in history["steps"] if step["op"] == "write"]
    coverage = verify_native_coverage(root, dataset=dataset, expected=expected, quiescent=True)
    diagnostic = (root / "native-diagnostics.json").read_bytes()
    warnings = review(root / "native-diagnostics.json")
    recovery = out / "readback"
    recovery.mkdir()
    (recovery / "original-diagnostics.json").write_bytes(diagnostic)
    prior.p.dump(recovery / "admission.json", {
        "warnings": warnings, "verified_native_data_count": coverage["native_data_count"],
        "verified_input_count": coverage["input_count"], "input_receipt_sha256": coverage["inputs_sha256"],
        "original_diagnostic_sha256": hashlib.sha256(diagnostic).hexdigest(),
        "provider_calls": 0, "writes_repeated": 0,
    })
    os.environ.update(HF_HUB_CACHE=str(prior.ADAPTERS / "tokenizer-cache"), TRANSFORMERS_OFFLINE="1")
    encoder = prior.p.make_embedder(prior.p.config())
    gateway = LookupGateway(None, encoder, SimpleNamespace(out=recovery, check=lambda: None), "cognee")
    settings = CogneeSettings(
        str(prior.COG), root, dataset, gateway.url, "native-deepseek", gateway.key,
        gateway.url, encoder.fingerprint.model, 384, gateway.key, chunk_size=254,
        timeout_seconds=120, request_timeout_seconds=90, native_llm_timeout_seconds=90,
    )
    prior.OUT = recovery
    started = time.monotonic()
    try:
        asyncio.run(search(settings, history, recovery))
    finally:
        gateway.server.shutdown()
        gateway.server.server_close()
    rows = [json.loads(line) for line in (recovery / "packets.jsonl").read_bytes().splitlines()]
    assert len(rows) == sum(step["op"] == "ask" for step in history["steps"])
    assert all(row["status"] == "ok" for row in rows)
    prior.p.dump(out / "recovered-result.json", {
        **result, "status": "recovered", "readback_seconds": time.monotonic() - started,
        "readback_provider_requests": 0, "coverage_after_original_ingestion": len(expected),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope")
    main(parser.parse_args().scope)
