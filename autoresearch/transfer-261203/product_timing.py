"""Re-ingest the frozen public pilot and time both database-backed GluoMem paths."""

import json
import math
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from gluomem_bench.optimization.chrono_gluo import GluoHistory, build_runtime, pack_evidence
from gluomem_bench.optimization.chrono_reader import rows, sha
from gluomem_bench.optimization.unified_public import OUT as PUBLIC

HERE = Path(__file__).resolve().parent


def main():
    data = json.loads((PUBLIC / "inputs/holdout.json").read_bytes())
    if sha(data) != json.loads((PUBLIC / "freeze.json").read_bytes())["corpus_hash"]:
        raise ValueError("Pilot source changed")
    expected = {
        arm: {r["id"]: r["text"] for r in rows(path)}
        for arm, path in {
            "hybrid": PUBLIC / "gluo/packets.jsonl",
            "turns": HERE / "conversation/unexpanded/packets.jsonl",
        }.items()
    }
    cfg, embedder, extractors = build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    if hasattr(embedder, "_load"):
        embedder._load()
    timings = []
    with TemporaryDirectory() as scratch:
        for h in data["histories"]:
            with GluoHistory(
                Path(scratch) / (h["id"] + ".mind"), cfg, embedder, extractors, history_id=h["id"]
            ) as memory:
                admitted = []
                for s in h["steps"]:
                    if s["op"] == "write":
                        admitted.append(memory.apply(s)["source_event_row_id"])
                        continue
                    for repeat in range(3):
                        order = ["hybrid", "turns"]
                        if (int(s["id"][1:]) + repeat) % 2:
                            order.reverse()
                        for arm in order:
                            start = perf_counter()
                            if arm == "turns":
                                output = memory.client.recall_transcript(
                                    s["query"],
                                    source_event_row_ids=admitted,
                                    scope=memory.scope,
                                    join_pages=True,
                                )
                            else:
                                output = pack_evidence(memory.retrieve(s))
                            elapsed = (perf_counter() - start) * 1000
                            timings.append(
                                {
                                    "dataset": h["id"],
                                    "id": s["id"],
                                    "repeat": repeat,
                                    "arm": arm,
                                    "ms": elapsed,
                                    "matched": output == expected[arm][s["id"]],
                                }
                            )
    summary = {}
    for arm in expected:
        values = sorted(row["ms"] for row in timings if row["arm"] == arm)
        summary[arm] = {
            "p50_ms": statistics.median(values),
            "p95_ms": values[math.ceil(0.95 * len(values)) - 1],
            "matched": sum(row["matched"] for row in timings if row["arm"] == arm),
            "lookups": len(values),
        }
    (HERE / "product-timing.json").write_text(
        json.dumps({"summary": summary, "trials": timings}, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
