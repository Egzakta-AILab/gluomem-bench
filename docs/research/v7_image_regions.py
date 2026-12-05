"""Known-asset recall followed by opening a pixel region on a content-addressed image."""

import argparse
import gzip
import hashlib
import json
import re
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.harnesses.tools import MemoryToolPack

REGIONS = (
    ("upper left", "горе лево"),
    ("upper right", "горе десно"),
    ("lower left", "доле лево"),
    ("lower right", "доле десно"),
)
HEADER = b"P5\n16 16\n16\n"


def cell(pixels, position):
    y, x = divmod(position, 2)
    return pixels[y * 8 : y * 8 + 8, x * 8 : x * 8 + 8]


def run(client, directory, data, *, tool_factory=MemoryToolPack):
    train, held = np.split(np.random.default_rng(1371).permutation(len(data)), [1024])
    train_x, train_y = data[train, :-1], data[train, -1]
    majority = int(np.bincount(train_y).argmax())
    pages = []
    for p, indices in enumerate(held[: len(held) // 4 * 4].reshape(-1, 4)):
        pixels = np.empty((16, 16), dtype=np.uint8)
        for j, idx in enumerate(indices):
            cell(pixels, j)[:] = data[idx, :-1].reshape(8, 8)
        raw = HEADER + pixels.tobytes()
        ref = hashlib.sha256(raw).hexdigest()
        (directory / ref).write_bytes(raw)
        name = "folio" + hashlib.sha256(str(p).encode()).hexdigest()[:12]
        client.ingest_event(
            event_id=name,
            source_ref=ref,
            source_type="document",
            content=f"Register {name}. Scanned page with four handwritten fields.",
        )
        pages.append((name, ref, indices))
    pack = tool_factory(client, default_scope=client.store.scope, include_extended_tools=True)
    assets = {ref: directory / ref for _, ref, _ in pages}

    def read_digit(block):
        distances = ((train_x.astype(np.int32) - block.reshape(1, -1)) ** 2).sum(axis=1)
        return int(train_y[distances.argmin()])

    def open_region(ref, position):
        if ref not in assets:
            return None
        raw = assets[ref].read_bytes()
        if hashlib.sha256(raw).hexdigest() != ref or not raw.startswith(HEADER):
            raise ValueError("Image failed source verification")
        pixels = np.frombuffer(raw[len(HEADER) :], dtype=np.uint8).reshape(16, 16)
        return read_digit(cell(pixels, position))

    for name, expected_ref, indices in pages:
        for j, idx in enumerate(indices):
            for lang, prompt in enumerate(
                (
                    f"Which digit is at the {REGIONS[j][0]} on {name}?",
                    f"Који број пише {REGIONS[j][1]} на листу {name}?",
                )
            ):
                result = pack.dispatch(
                    "memory_recall_transcript", {"query": prompt, "max_bytes": 256}
                )
                citations = result["citations"]
                ref = citations[0]["source_ref"] if citations else None
                position = next(i for i, terms in enumerate(REGIONS) if terms[lang] in prompt)
                guess = open_region(ref, position)
                wrong = open_region(ref, (position + 1) % 4)
                # A deterministic host can check the caller's explicit register ID
                # against any returned citation, then issue one focused follow-up.
                mentioned = re.search(r"\bfolio[0-9a-f]{12}\b", prompt).group()
                scoped_refs = {c["event_id"]: c["source_ref"] for c in citations}
                followup = mentioned not in scoped_refs
                if followup:
                    second = pack.dispatch(
                        "memory_recall_transcript", {"query": mentioned, "max_bytes": 256}
                    )
                    scoped_refs = {c["event_id"]: c["source_ref"] for c in second["citations"]}
                selected = scoped_refs.get(mentioned)
                answer = open_region(selected, position)
                gold = int(data[idx, -1])
                yield dict(
                    page=name,
                    sample=int(idx),
                    lang=("en", "sr")[lang],
                    region=j,
                    page_hit=ref == expected_ref,
                    followup=followup,
                    resolved_page=selected == expected_ref,
                    resolved_correct=answer == gold,
                    abstained=selected is None,
                    correct=guess == gold,
                    gold=gold,
                    prediction=guess,
                    wrong_region=wrong == gold,
                    text_prior=majority == gold,
                    oracle=read_digit(data[idx, :-1]) == gold,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    source = files("sklearn").joinpath("datasets/data/digits.csv.gz")
    with source.open("rb") as f, gzip.open(f, "rt") as digits:
        data = np.loadtxt(digits, delimiter=",", dtype=np.int16)
    if data.shape != (1797, 65):
        raise ValueError("Unexpected digit dataset")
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
        TemporaryDirectory() as tmp,
        EmbeddedMemoryClient.open(
            Path(tmp) / "archive.mind",
            cfg=cfg,
            embedder=MockEmbedder(dim=16),
            reranker=None,
            extractors=None,
        ) as client,
    ):
        records = list(run(client, Path(tmp), data))
    with gzip.open(args.output, "wt", encoding="utf-8") as out:
        for r in records:
            out.write(json.dumps(r) + "\n")
    print(
        {
            k: sum(r[k] for r in records)
            for k in ("page_hit", "correct", "text_prior", "wrong_region", "oracle")
        },
        len(records),
    )


if __name__ == "__main__":
    main()
