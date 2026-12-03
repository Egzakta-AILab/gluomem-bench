"""Replay the shared field panel with the product's source-first chat writer."""

import argparse
import hashlib
import json
import tempfile
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import perf_counter

import gluomem
from replay_incumbent import HISTORICAL_REQUEST, collect_witnesses, emit, historical_request

from gluomem_bench.optimization import chrono_gluo

HERE = Path(__file__).resolve().parent


class RejectModelCalls:
    """Abort on any attempt to invoke an extraction or consolidation method."""

    def __getattr__(self, name):
        raise RuntimeError(f"Unexpected extractor call in zero-model run: {name}")


def timed_packet(stream, question, operation):
    started = perf_counter()
    try:
        payload = operation()
    except Exception as exc:
        payload = {"text": "", "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    emit(stream, id=question["id"], latency_ms=(perf_counter() - started) * 1000, **payload)


def hybrid_packet(replay, question):
    evidence = replay.retrieve(question)
    return {"text": chrono_gluo.pack_evidence(evidence), "evidence": evidence, "status": "ok"}


def field_packet(replay, question, max_bytes):
    selection = replay.client.recall_evidence(
        question["query"],
        subject=question.get("subject"),
        fields=question["fields"],
        include_history=historical_request(question["query"]),
        max_bytes=max_bytes,
    )
    return {"text": selection.rendered, "status": "ok"}


def replay_panel(panel, out):
    chrono_gluo.HISTORICAL_REQUEST = HISTORICAL_REQUEST
    cfg, embedder, _ = chrono_gluo.build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    if hasattr(embedder, "_load"):
        embedder._load()
    with ExitStack() as stack:
        databases = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=out)))
        streams = {
            name: stack.enter_context((out / f"{name}.jsonl").open("w", encoding="utf-8"))
            for name in ("packets", "field", "field-4k", "sources", "writes")
        }
        for history in panel["histories"]:
            history_id = history["id"]
            store = databases / (history_id + ".mind")
            with chrono_gluo.GluoHistory(
                store,
                cfg,
                embedder,
                RejectModelCalls(),
                history_id=history_id,
            ) as replay:
                for step in history["steps"]:
                    if step["op"] != "ask":
                        started = perf_counter()
                        receipt = replay.apply(step)
                        emit(
                            streams["writes"],
                            history_id=history_id,
                            step=step["op"],
                            source=step["source"],
                            time=step["time"],
                            latency_ms=(perf_counter() - started) * 1000,
                            result=receipt,
                        )
                        continue

                    timed_packet(streams["packets"], step, partial(hybrid_packet, replay, step))
                    for arm, budget in (("field", 1536), ("field-4k", 4096)):
                        timed_packet(
                            streams[arm],
                            step,
                            partial(field_packet, replay, step, budget),
                        )
                    started = perf_counter()
                    evidence = collect_witnesses(replay, step)
                    emit(
                        streams["sources"],
                        id=step["id"],
                        time=step["time"],
                        evidence=evidence,
                        status="ok",
                        latency_ms=(perf_counter() - started) * 1000,
                    )
            files = {path.name: path.stat().st_size for path in databases.glob(store.name + "*")}
            emit(
                streams["writes"],
                history_id=history_id,
                files=files,
                store_bytes=sum(files.values()),
            )
            print(history_id, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=HERE / "holdout.json")
    parser.add_argument("--out", type=Path, default=HERE / "source-first")
    args = parser.parse_args()
    corpus = args.panel.read_bytes()
    package = Path(gluomem.__file__).resolve().parent
    product_files = (
        "client/sdk.py",
        "config/app_config.py",
        "context/evidence_selection.py",
        "frames/lifecycle.py",
        "search/hybrid.py",
        "search/sources.py",
        "write/events.py",
    )
    manifest = {
        "panel_sha256": hashlib.sha256(corpus).hexdigest(),
        "product_sha256": {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in product_files
        },
        "writer": "source_first",
        "correction_cognify": False,
        "field_budgets_bytes": [1536, 4096],
    }
    args.out.mkdir(exist_ok=False)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    replay_panel(json.loads(corpus), args.out)
    (args.out / "usage.json").write_text(
        json.dumps({"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0}) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
