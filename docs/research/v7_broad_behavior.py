"""Replay existing revision and image tasks at the original tool budgets in all three arms."""

import gzip
import json
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import v7_handoffs
import v7_image_regions
from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.harnesses.tools import MemoryToolPack


def trial(family, limit, data):
    calls = []

    class Metered(MemoryToolPack):
        def dispatch(self, name, args):
            if name == "memory_recall_transcript":
                if limit is not None:
                    args = dict(args, source_limit=limit)
                r = super().dispatch(name, args)
                calls.append((args["query"], r["bytes_used"]))
                return r
            return super().dispatch(name, args)

    cfg = load_config(
        {
            "dspy.model": "deepseek-flash",
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
            "write.source_first": True,
            "search.rerank.enabled": False,
        }
    )
    with (
        TemporaryDirectory() as scratch,
        EmbeddedMemoryClient.open(
            Path(scratch) / "case.mind",
            cfg=cfg,
            embedder=MockEmbedder(dim=16),
            extractors=None,
            reranker=None,
        ) as client,
    ):
        if family == "handoffs":
            rows = v7_handoffs.run(client, tool_factory=Metered)
            position = 0
            for row in rows:
                if row["stage"] == "expand":
                    yield row["project"], row["stage"], calls[position - 1][0], row["success"], 0, 0
                else:
                    q, b = calls[position]
                    position += 1
                    yield row["project"], row["stage"], q, row["success"], b, 1
            assert position == len(calls)
        else:
            for row in v7_image_regions.run(client, Path(scratch), data, tool_factory=Metered):
                q = calls[0][0]
                yield (
                    row["page"],
                    f"{row['lang']}/{row['region']}",
                    q,
                    row["resolved_correct"],
                    sum(b for _, b in calls),
                    len(calls),
                )
                calls.clear()


def main():
    source = files("sklearn").joinpath("datasets/data/digits.csv.gz")
    with source.open("rb") as f, gzip.open(f, "rt") as z:
        data = np.loadtxt(z, delimiter=",", dtype=np.int16)
    out = Path(__file__).resolve().parents[3] / "tmp/v7-broad/behavior.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for family in ("handoffs", "image_regions"):
            results = {}
            for label, limit in (("one", 1), ("two", 2), ("wide", None)):
                for group, task, q, success, b, calls in trial(family, limit, data):
                    row = results.setdefault(
                        (group, task),
                        dict(
                            family=family,
                            id=group + "/" + task,
                            group=group,
                            task=task,
                            question=q,
                            arms={},
                        ),
                    )
                    row["arms"][label] = dict(hit=success, bytes=b, calls=calls)
            for row in results.values():
                f.write(json.dumps(row) + "\n")
            print(family, len(results), flush=True)


if __name__ == "__main__":
    main()
