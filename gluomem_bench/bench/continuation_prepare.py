"""Freeze isolated development receipts from a pinned offline TopK snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from gluomem.client import sdk
from gluomem.search import late_interaction

from . import continuation_panel as panel


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def store(path: Path, payload) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)


def prepare(output: Path, snapshot: Path) -> None:
    if snapshot.resolve(strict=True).name != panel.TOPK_REVISION:
        raise ValueError("Use the pinned local TopK snapshot")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    encoder = late_interaction.TopKMultiVectorEncoder(
        snapshot, dim=256, device="cpu", dtype="float32", index_token_vectors=True, batch_size=4
    )
    store(
        output / "manifest.json",
        {
            "encoder": encoder.fingerprint.as_dict(),
            "index_token_vectors": True,
            "device": "cpu",
            "batch_size": 4,
            "versions": {k: version(k) for k in ["transformers", "torch", "numpy"]},
            "panel": digest(Path(panel.__file__)),
            "sdk": digest(Path(sdk.__file__)),
            "encoder_code": digest(Path(late_interaction.__file__)),
            "prepare": digest(Path(__file__)),
            "development": [asdict(c) for c in panel.development()],
        },
    )
    hashes = {}
    for case in panel.development():
        then = time.perf_counter()
        trials = panel.build_trials(case, embedder=encoder)
        path = output / f"{case.index:03d}.json"
        store(path, [asdict(t) for t in trials])
        hashes[path.name] = digest(path)
        invalid = [t.arm for t in trials if not t.packet_valid]
        print(case.index, round(time.perf_counter() - then, 2), "invalid", invalid, flush=True)
    store(output / "receipt.json", {"sha256": hashes, "elapsed_s": time.perf_counter() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    prepare(args.output, args.snapshot)
