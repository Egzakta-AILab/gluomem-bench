"""Acquire native Mem0 packets from a frozen, chronological replay file."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import StringIO
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
from gluomem_bench.optimization import campaign, chrono_gluo, metering

HERE = Path(__file__).resolve().parent
DEFAULT_CORPUS = HERE.parent / "decision-reader-261203/holdout-fresh/holdout.json"
sys.path.insert(0, str(HERE.parent / "field-product-261203"))
import replay_mem0
from chrono_competitors import ADAPTERS, MAX_OUTPUT, MEM, p


def embedder_identity(model):
    """Record a cached Hugging Face snapshot without its machine-local cache path."""
    path = Path(model)
    if len(path.parts) >= 3 and path.parent.name == "snapshots":
        cache_name = path.parent.parent.name
        if cache_name.startswith("models--"):
            return {
                "embedder": cache_name.removeprefix("models--").replace("--", "/"),
                "embedder_revision": path.name,
            }
    return {"embedder": path.name if path.is_absolute() else model}


def validate(histories):
    seen_histories, seen_queries = set(), set()
    for history in histories:
        scope = history["id"]
        if scope in seen_histories or Path(scope).name != scope or scope in {".", ".."}:
            raise ValueError(f"Duplicate or invalid history ID: {scope}")
        seen_histories.add(scope)
        for step in history["steps"]:
            operation = step["op"]
            if operation == "ask":
                if step["id"] in seen_queries:
                    raise ValueError(f"Duplicate request: {step['id']}")
                seen_queries.add(step["id"])
            elif operation not in {"write", "correct", "withdraw"}:
                raise ValueError(f"Unknown operation in {scope}: {operation}")


class PacketFile:
    def __init__(self, stream):
        self.stream = stream

    def write(self, line):
        if line.strip():
            packet = json.loads(line)
            replay_mem0.emit(self.stream, **{
                key: packet[key] for key in ("id", "text", "status", "latency_ms")
            })

    def flush(self):
        self.stream.flush()


def acquire_history(history, encoder, ledger, key):
    buffers = [StringIO() for _ in range(3)]
    replay_mem0.replay_history(history, encoder, ledger, key, *buffers)
    return tuple(buffer.getvalue() for buffer in buffers)


def search_public(memory, scope, step, versions, current, primary):
    started = perf_counter()
    try:
        hits = memory.search(step["query"], filters={"user_id": scope}, top_k=10)["results"]
        packet = replay_mem0.packet_text(hit["memory"] for hit in hits)
        status, error = "ok", None
    except Exception as exc:
        packet, status = "", "error"
        error = f"{type(exc).__name__}: {exc}"
    row = dict(id=step["id"], text=packet, status=status, error=error,
               latency_ms=(perf_counter() - started) * 1000)
    replay_mem0.emit(current, **row)
    replay_mem0.emit(primary, **row, lineage_status="not_requested")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=HERE / "mem0")
    parser.add_argument("--run", default="dec03-unified-mem0")
    parser.add_argument("--cap-usd", type=float, default=2.0)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    public = args.run == "dec03-unified-public-mem0"
    cap = 2.75 if public else 2.0
    if not 0 < args.cap_usd <= cap:
        parser.error(f"Expected a cap of at most ${cap:g}")
    corpus = args.corpus.read_bytes()
    histories = json.loads(corpus)["histories"]
    validate(histories)
    if public:
        if any(s["op"] not in {"write", "ask"} for h in histories for s in h["steps"]):
            parser.error("Public replay expects writes and requests")
        replay_mem0.document = lambda step: step["text"]
        replay_mem0.search = search_public
    fingerprint = hashlib.sha256(corpus).hexdigest()
    key = os.environ.pop("OPENROUTER_API_KEY", None) or dotenv_values(
        campaign.HERE.parents[3] / ".env.local"
    ).get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY is required")
    os.environ.update(FASTEMBED_CACHE_PATH=str(MEM / "fastembed-cache"),
                      HF_HUB_CACHE=str(ADAPTERS / "tokenizer-cache"),
                      MEM0_TELEMETRY="False")
    _, encoder, _ = chrono_gluo.build_runtime("none")
    if hasattr(encoder, "_load"):
        encoder._load()
    args.out.mkdir(parents=True)
    replay_mem0.OUT = args.out
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER, args.run, metering.micros(args.cap_usd), fingerprint,
    )
    campaign.write_json(args.out / "manifest.json", {
        "run": args.run, "cap_usd": args.cap_usd, "input_sha256": fingerprint,
        "model": p.MODEL, "mem0_version": importlib.metadata.version("mem0ai"),
        "qdrant_version": importlib.metadata.version("qdrant-client"),
        **embedder_identity(encoder.fingerprint.model), "temperature": 0, "reasoning_enabled": False,
        "max_output_tokens": MAX_OUTPUT, "top_k": 10, "packet_max_bytes": 4096,
        "workers": args.workers, "provider_data_collection": "deny",
        "provider_max_price": {"prompt": 0.30, "completion": 1.20, "request": 0},
        "ordering_time_in_text": not public,
        "inference_on_write": True, "storage": "separate local Qdrant and SQLite history per history",
    })
    try:
        with ExitStack() as stack:
            def output(name):
                return stack.enter_context((args.out / name).open("w", encoding="utf-8"))

            current = output("current-packets.jsonl")
            history_details = output("historical-packets-details.jsonl")
            final = PacketFile(output("packets.jsonl"))
            writes = output("writes.jsonl")

            class HistoryFile:
                def write(self, line):
                    history_details.write(line)
                    final.write(line)

                def flush(self):
                    history_details.flush()
                    final.flush()

            expanded = HistoryFile()
            if args.workers == 1:
                for history in histories:
                    replay_mem0.replay_history(history, encoder, ledger, key, current, expanded, writes)
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    jobs = [pool.submit(acquire_history, history, encoder, ledger, key)
                            for history in histories]
                    for job in jobs:
                        current_rows, history_rows, write_rows = job.result()
                        current.write(current_rows)
                        for line in StringIO(history_rows):
                            expanded.write(line)
                        writes.write(write_rows)
    finally:
        campaign.write_json(args.out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, args.run))


if __name__ == "__main__":
    main()
