"""Chronological replay using native Mem0 and Cognee stores."""

import argparse
import asyncio
import concurrent.futures
from contextlib import closing
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2]
SUITE = WORK / "tmp/deepseek-suite-50"
OUT = HERE / "competitors"
sys.path.insert(0, str(SUITE / "native-comparison"))
from compare import COG, HERE as ADAPTERS, MEM, Gateway, ReaderClient, p
from gluomem_bench.optimization.metering import Ledger, micros, trace_scope

MAX_OUTPUT = 8192
RESERVE = 325_000  # 1,048,576 input at $0.30/M plus 8,192 output at $1.20/M.
PACKET_LOCK = threading.Lock()
NATIVE_SPAWN = asyncio.create_subprocess_exec


async def scoped_cognee_worker(*args, **kwargs):
    if len(args) >= 5 and args[4] == "--graph-worker":
        assert Path(args[3]).name == "cognee_graph.py"
        args = (*args[:3], str(OUT / "cog-worker/cognee_graph.py"), *args[4:])
    return await NATIVE_SPAWN(*args, **kwargs)


class MeteredGateway(Gateway):
    def __init__(self, client, encoder, ledger, system, out):
        super().__init__(client, encoder, SimpleNamespace(out=out, check=lambda: None), system)
        self.ledger = ledger
        self.case = ""
        self.requests = 0

    def handle(self, path, body):
        if path == "/v1/embeddings":
            return super().handle(path, body)
        if path != "/v1/chat/completions" or body.get("stream"):
            raise ValueError("Unsupported native route")
        if body.get("model") not in (p.MODEL, "openai/" + p.MODEL, "native-deepseek"):
            raise ValueError("Unexpected native model")
        body.update(model=p.MODEL, temperature=0, reasoning={"enabled": False})
        cap = body.pop("max_completion_tokens", body.get("max_tokens", MAX_OUTPUT))
        body["max_tokens"] = min(cap or MAX_OUTPUT, MAX_OUTPUT)
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        with trace_scope(self.phase, case_id=self.case, candidate=self.system):
            row = self.ledger.reserve("student", p.MODEL, digest, RESERVE)
        self.requests += 1
        start = time.monotonic()
        response = self.client.post(p.BASE + "/chat/completions", json=body, timeout=90)
        if response.status_code != 200:
            raise RuntimeError(f"OpenRouter HTTP {response.status_code}")
        value = response.json()
        usage = value["usage"]
        prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
        receipt = value.get("id")
        model = value["model"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
        self.ledger.settle(row, micros(usage["cost"]), prompt, completion,
                           round((time.monotonic() - start) * 1000), receipt, "provider_cost",
                           details=(model, cached, reasoning, None))
        p.append(self.budget.out / "provider-receipts.jsonl", {"ledger_id": row, "receipt": receipt,
                 "op": self.phase, "case": self.case, "input_tokens": prompt, "output_tokens": completion,
                 "total_usd": usage["cost"], "cost_details": usage.get("cost_details")})
        choice = value["choices"][0]
        if model != p.MODEL or choice["finish_reason"] not in {"stop", "tool_calls"}:
            raise ValueError("Unexpected model or incomplete generation")
        if self.system == "mem0":
            from gluomem_bench.bench.mem0 import inspect_native_extraction
            self.responses.append(inspect_native_extraction(choice["message"]["content"]))
        return value


def memory_instance(gateway, out):
    from mem0 import Memory
    from gluomem_bench.bench.mem0 import SharedMem0Embedding

    memory = Memory.from_config({
        "llm": {"provider": "openai", "config": {"model": p.MODEL, "openai_base_url": gateway.url,
                "api_key": gateway.key, "temperature": 0, "max_tokens": MAX_OUTPUT}},
        "embedder": {"provider": "openai", "config": {"model": gateway.encoder.fingerprint.model,
                     "embedding_dims": 384, "openai_base_url": gateway.url, "api_key": gateway.key}},
        "vector_store": {"provider": "qdrant", "config": {"collection_name": "mem0", "path": str(out / "qdrant"),
                         "on_disk": True, "embedding_model_dims": 384}},
        "history_db_path": str(out / "history.db"),
    })
    original = memory.embedding_model
    original.client.close()
    memory.embedding_model = SharedMem0Embedding(gateway.encoder, original.config)
    return memory


def document(step):
    return f"[{step['time']}] {step['text']}"


def packet(system, step, start, units=None, exc=None):
    text = "\n".join(units or []).encode("utf-8")[:4096].decode("utf-8", errors="ignore")
    row = dict(arm=system, id=step["id"], text=text, status="error" if exc else "ok",
               latency_ms=(time.monotonic() - start) * 1000)
    if exc:
        row.update(error=type(exc).__name__, reason=str(exc)[:260])
    with PACKET_LOCK:
        p.append(OUT / "packets.jsonl", row)


def write_receipt(out, step, start, details=None, exc=None):
    row = dict(op=step["op"], source=step["source"], time=step["time"], status="error" if exc else "ok",
               latency_ms=(time.monotonic() - start) * 1000)
    if exc:
        row.update(error=type(exc).__name__, reason=str(exc)[:260], native=getattr(exc, "native_diagnostic", None))
    else:
        row["native"] = details
    p.append(out / "writes.jsonl", row)


def step_scope(gateway, history, step):
    gateway.phase = step["op"]
    gateway.case = step.get("id") or f"{history}:{step['source']}:{step['time']}"
    return time.monotonic()


def replay_mem(gateway, out, history):
    from gluomem_bench.bench.mem0 import close_mem0_memory

    scope = history["id"]
    memory = memory_instance(gateway, out)
    try:
        for step in history["steps"]:
            start = step_scope(gateway, scope, step)
            op = step["op"]
            if op == "ask":
                try:
                    hits = memory.search(step["query"], filters={"user_id": scope}, top_k=10)["results"]
                    packet("mem0", step, start, [f"[{(h.get('metadata') or {}).get('event_time', '')}] {h['memory']}" for h in hits])
                except Exception as exc:
                    packet("mem0", step, start, exc=exc)
                continue
            try:
                source = step["source"]
                metadata = {"source": source, "event_time": step["time"]}
                if op == "write":
                    previous = len(gateway.responses)
                    actions = memory.add([{"role": "user", "content": document(step)}],
                                         user_id=scope, infer=True, metadata=metadata)["results"]
                    if len(gateway.responses) == previous:
                        raise RuntimeError("Missing native Mem0 model extraction")
                    details = {"actions": actions, "extraction": gateway.responses[previous:]}
                else:
                    items = memory.get_all(filters={"user_id": scope}, top_k=1000)["results"]
                    ids = [item["id"] for item in items if (item.get("metadata") or {}).get("source") == source]
                    if not ids:
                        raise LookupError("Source keys have no native Mem0 memories")
                    if op == "correct":
                        memory.update(ids[0], text=step["text"], metadata=metadata)
                        for stale in ids[1:]:
                            memory.delete(stale)
                    elif op == "withdraw":
                        for stale in ids:
                            memory.delete(stale)
                    details = {"resolved_ids": ids, "retained_id": ids[0] if op == "correct" else None}
                write_receipt(out, step, start, details)
            except Exception as exc:
                write_receipt(out, step, start, exc=exc)
    finally:
        close_mem0_memory(memory)


async def replay_cog(gateway, out, history):
    from gluomem_bench.bench.cognee_graph import CogneeGraphEvidenceBackend
    from gluomem_bench.bench.comparison_backends import CogneeSettings

    scope = history["id"]
    settings = CogneeSettings(str(COG), out / "native", "history-" + scope.lower().replace("_", "-"),
                              gateway.url, "native-deepseek", gateway.key,
                              gateway.url, gateway.encoder.fingerprint.model, 384, gateway.key,
                              max_completion_tokens=MAX_OUTPUT, chunk_size=254, timeout_seconds=240,
                              request_timeout_seconds=90, native_llm_timeout_seconds=90)
    backend = CogneeGraphEvidenceBackend(settings)
    initialized = False
    try:
        for step in history["steps"]:
            start = step_scope(gateway, scope, step)
            if step["op"] == "ask":
                try:
                    hits = await backend.search(step["query"], top_k=10) if initialized else []
                    packet("cognee", step, start, [h.text for h in hits])
                except Exception as exc:
                    packet("cognee", step, start, exc=exc)
                continue
            try:
                details = await backend._rpc(step["op"], source=step["source"],
                                             text=None if step["op"] == "withdraw" else document(step))
                if step["op"] == "write":
                    initialized = True
                write_receipt(out, step, start, details)
            except Exception as exc:
                write_receipt(out, step, start, exc=exc)
    finally:
        await backend.close()


def prepare_cognee_worker():
    """Extend the established graph worker with native source-ID mutations."""
    base = ADAPTERS / "capacity-worker"
    target = OUT / "cog-worker"
    target.mkdir(exist_ok=True)
    for name in ("cognee_native_boundary.py", "comparison_backends.py"):
        shutil.copyfile(base / name, target / name)
    original = (base / "cognee_graph.py").read_text(encoding="utf-8")
    begin = original.index('                if operation == "add":')
    end = original.index('                elif operation == "search":', begin)
    operations = (HERE / "chrono_cognee_operations.py.txt").read_text(encoding="utf-8")
    worker = original[:begin] + operations + original[end:]
    marker = "    native = settings = pins = None\n"
    assert worker.count(marker) == 1
    worker = worker.replace(marker, marker + "    source_ids = {}\n    dataset_id = None\n")
    (target / "cognee_graph.py").write_text(worker, encoding="utf-8")


def run_arm(system, histories, ledger, key):
    encoder = p.make_embedder(p.config())
    for history in histories:
        out = OUT / system / history["id"]
        out.mkdir(parents=True, exist_ok=False)
        if system == "mem0":
            os.environ["MEM0_DIR"] = str(out / "mem0-home")
        started = time.monotonic()
        with ReaderClient(headers={"Authorization": "Bearer " + key}, timeout=90, follow_redirects=False) as client:
            gateway = MeteredGateway(client, encoder, ledger, system, out)
            status = "completed"
            try:
                if system == "mem0":
                    replay_mem(gateway, out, history)
                else:
                    asyncio.run(replay_cog(gateway, out, history))
            except Exception:
                status = "failed"
                (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            finally:
                gateway.server.shutdown()
                gateway.server.server_close()
            p.dump(out / "result.json", dict(status=status, seconds=time.monotonic() - started,
                   native_store_bytes=sum(path.stat().st_size for path in out.rglob("*") if path.is_file()),
                   provider_requests=gateway.requests))
        print(system, history["id"], status, flush=True)


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("mem0", "cognee"))
    parser.add_argument("--history")
    parser.add_argument("--run", default="dec03-chrono-competitors")
    parser.add_argument("--cap-micros", type=int, default=4_000_000)
    parser.add_argument("--retry", help="Fresh output subdirectory and existing run ledger")
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    assert args.run.startswith("dec03-chrono-")
    assert 0 < args.cap_micros <= 4_000_000
    root = HERE / "stress" if args.stress else HERE
    if args.stress and (not args.run.startswith("dec03-chrono-stress-competitors") or args.cap_micros > 1_200_000):
        parser.error("Stress replay requires a dedicated run with a cap at or below $1.20")
    OUT = root / "competitors"
    corpus = root / "holdout.json"
    histories = json.loads(corpus.read_bytes())["histories"]
    if args.stress and len(histories) != 4:
        parser.error("Stress replay requires four frozen holdout histories")
    if args.history:
        histories = [h for h in histories if h["id"] == args.history]
        assert histories
    key = os.environ.pop("OPENROUTER_API_KEY", None) or p.dotenv_values(WORK.parent / ".env.local")["OPENROUTER_API_KEY"]
    os.environ.update(FASTEMBED_CACHE_PATH=str(MEM / "fastembed-cache"),
                      HF_HUB_CACHE=str(ADAPTERS / "tokenizer-cache"))
    if args.retry:
        if not args.arm or not args.history or not args.retry.isidentifier():
            parser.error("Retry requires a named output folder, one arm and one history")
        OUT = OUT / args.retry
    OUT.mkdir(parents=True, exist_ok=True)
    if args.arm != "mem0":
        prepare_cognee_worker()
    ledger_path = SUITE / "openrouter.sqlite"
    fingerprint = p.digest(corpus)
    if args.retry:
        ledger = Ledger.__new__(Ledger)
        ledger.uri = ledger_path.resolve().as_uri() + "?mode=rw"
        ledger.run, ledger.cap = args.run, args.cap_micros
        with closing(ledger.connect()) as db:
            existing = db.execute("SELECT cap, fingerprint FROM optimization_runs WHERE run=?", (args.run,)).fetchone()
        if existing != (args.cap_micros, fingerprint):
            raise ValueError("Retry requires matching run, cap and corpus")
    else:
        ledger = Ledger(ledger_path, args.run, args.cap_micros, fingerprint)
    arms = (args.arm,) if args.arm else ("mem0", "cognee")
    workloads = [(arm, batch) for arm in arms for batch in
                 ((histories[::2], histories[1::2]) if args.stress and arm == "cognee" and len(histories) > 1 else (histories,))]
    # Three in-flight provider reservations sum to $0.975 under the $1.20 cap.
    with patch.object(asyncio, "create_subprocess_exec", scoped_cognee_worker), concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run_arm, arm, batch, ledger, key) for arm, batch in workloads]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
