"""Acquire one additional native hybrid recall per frozen request, without gold."""

import hashlib
import json
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from gluomem_bench.optimization import chrono_gluo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "field-product-261203"))
from replay_incumbent import HISTORICAL_REQUEST, emit
from replay_source_first import RejectModelCalls


def followup(question):
    if question["kind"] == "action":
        names = ", ".join(field.replace("_", " ") for field in question["fields"])
        return question["query"] + "\nRelevant records for these fields: " + names + "."
    return question["query"] + "\nFind related source conversation and surrounding details."


def main():
    panel_bytes = (HERE / "holdout.json").read_bytes()
    freeze = json.loads((HERE / "freeze.json").read_bytes())
    digest = hashlib.sha256(panel_bytes).hexdigest()
    assert digest == freeze["sha256"]["holdout.json"]
    panel = json.loads(panel_bytes)
    chrono_gluo.HISTORICAL_REQUEST = HISTORICAL_REQUEST
    started = perf_counter()
    cfg, embedder, _ = chrono_gluo.build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    embedder._load()
    model_load_ms = (perf_counter() - started) * 1000
    output = HERE / "second-native.jsonl"
    with tempfile.TemporaryDirectory(dir=HERE) as databases, output.open(
        "x", encoding="utf-8"
    ) as stream:
        for history in panel["histories"]:
            hid = history["id"]
            with chrono_gluo.GluoHistory(
                Path(databases) / (hid + ".mind"), cfg, embedder, RejectModelCalls(),
                history_id=hid,
            ) as replay:
                for step in history["steps"]:
                    if step["op"] != "ask":
                        replay.apply(step)
                        continue
                    started = perf_counter()
                    query = followup(step)
                    items = replay.retrieve({**step, "query": query})
                    verified = [item for item in items if item["verified"]]
                    text = chrono_gluo.pack_evidence(verified, budget=4096)
                    emit(stream, id=step["id"], status="ok", query=query, evidence=verified,
                         text=text, latency_ms=(perf_counter() - started) * 1000)
    manifest = {
        "panel_sha256": digest,
        "packet_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "writer": "source_first",
        "lookup": "native hybrid, original chronology, one extra per case",
        "action_query": "request plus caller-declared field names with underscores replaced by spaces",
        "ordinary_query": "request plus fixed source and surrounding details suffix",
        "query_uses_gold": False,
        "verified_sources_only": True,
        "packet_max_bytes": 4096,
        "local_model": "all-MiniLM-L6-v2",
        "model_load_ms": model_load_ms,
        "dependencies": {name: version(name) for name in
                         ("transformers", "huggingface-hub", "tokenizers", "sentence-transformers")},
        "api_calls": 0,
    }
    with (HERE / "second-native-manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
