"""Verify captured calls, recompute exact scores, and aggregate by independent history."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean
from typing import Any

from . import continuation_panel as panel
from . import continuation_reader as reader
from . import continuation_select as selector
from .continuation_prepare import digest, store


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile(values: list, fraction: float):
    return sorted(values)[math.ceil(fraction * len(values)) - 1] if values else None


def _tokens(turn: dict) -> dict:
    try:
        body = json.loads(turn["raw"])
        usage = body["usage"]
        values = {
            field: usage[field] for field in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        if not all(type(n) is int and n >= 0 for n in values.values()):
            return {}
        if values["total_tokens"] != values["prompt_tokens"] + values["completion_tokens"]:
            return {}
        return values
    except (ValueError, TypeError, KeyError):
        return {}


def _score(trial: panel.Trial, record: dict, selected: bool) -> dict:
    request = selector.request if selected else reader.request
    turns = record["turns"]
    active = reader.visible(trial)
    if (
        not turns
        or trial.arm != record["arm"]
        or turns[0]["request"] != request(active, offer=bool(trial.deferred))
    ):
        raise ValueError("Wrong case order or reader input")
    expanded = bool(trial.deferred) and reader.expands(turns[0])
    if len(turns) != (2 if expanded else 1):
        raise ValueError("Unlogged or unexpected extra call")
    if expanded:
        active = trial
        if turns[1]["request"] != request(active, offer=False):
            raise ValueError("Expansion does not match the frozen delta")
    raw = reader.content(turns[-1])
    if selected:
        raw = selector.resolve(active, raw)
        if record["resolved"] != raw:
            raise ValueError("Receipt selection mismatch")
    grade = panel.grade(active, raw)
    if grade != record["score"]:
        raise ValueError("Replay score mismatch")
    try:
        obj = json.loads(raw, object_pairs_hook=panel._unique)
    except (ValueError, RecursionError):
        obj = {}
    if not isinstance(obj, dict):
        obj = {}
    usage = [_tokens(t) for t in turns]
    visible = {row.field for row in active.sources if row in trial.expected}
    return {
        **grade,
        "id": trial.case.index,
        "language": trial.case.language,
        "calls": len(turns),
        "pacing_ms": sum(turn["elapsed_ms"] for turn in turns),
        "unknown_usage": sum(not t for t in usage),
        "known_tokens": sum(t.get("total_tokens", 0) for t in usage),
        "known_prompt_tokens": sum(t.get("prompt_tokens", 0) for t in usage),
        "known_completion_tokens": sum(t.get("completion_tokens", 0) for t in usage),
        "max_prompt": max((t.get("prompt_tokens", 0) for t in usage), default=0),
        "recall_ms": trial.recall_ms,
        "coverage": trial.coverage,
        "send_true": obj.get("send") is True,
        "send_unknown": type(obj.get("send")) is not bool,
        "over_abstained": sum(field in obj and obj[field] is None for field in visible),
        "bad_turns": sum(not reader.content(t) for t in turns),
    }


def _aggregate(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        **{
            key: sum(r[key] for r in rows)
            for key in (
                "complete",
                "invalid_output",
                "packet_valid",
                "unsupported",
                "missed",
                "over_abstained",
                "send_true",
                "send_unknown",
                "bad_turns",
                "calls",
                "known_tokens",
                "unknown_usage",
                "known_prompt_tokens",
                "known_completion_tokens",
            )
        },
        "fields": {key: sum(r["fields"][key] for r in rows) for key in panel.FIELDS},
        "max_known_prompt": max(r["max_prompt"] for r in rows),
        "reader_p95_ms": _percentile([r["pacing_ms"] for r in rows], 0.95),
        "retrieval_p95_ms": _percentile(
            [r["recall_ms"] for r in rows if r["recall_ms"] is not None], 0.95
        ),
        "min_token_coverage": min(
            (r["coverage"] for r in rows if r["coverage"] is not None), default=None
        ),
        "failed_groups": [r["id"] for r in rows if not r["complete"]],
        "by_language": {
            lang: sum(r["complete"] for r in rows if r["language"] == lang)
            for lang in panel.LANGUAGES
        },
    }


def _paired(a: list[dict], b: list[dict]) -> dict:
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Pairs must stay within the same history")
    diffs = [int(x["complete"]) - int(y["complete"]) for x, y in zip(a, b, strict=True)]
    rng = random.Random(1213)
    draws = [100 * sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(10000)]
    return {
        "completion_difference_pp": 100 * mean(diffs),
        "bootstrap_95_pp": [_percentile(draws, q) for q in (0.025, 0.975)],
    }


def report(packets: Path, generations: Path) -> dict:
    info = _load(generations / "manifest.json")
    selected = "selector" in info
    cases = selector.sample() if selected else panel.development()
    if info["packets"] != digest(packets / "receipt.json") or info["configuration"] != digest(
        packets / "manifest.json"
    ):
        raise ValueError("Manifest mismatch")
    if info["panel"] != _load(packets / "manifest.json")["panel"]:
        raise ValueError("Panel changed between generation and retrieval")
    hashes = _load(packets / "receipt.json")["sha256"]
    outcomes = _load(generations / "receipt.json")["sha256"]
    if set(outcomes) != {f"{case.index:03d}.json" for case in cases}:
        raise ValueError("Incomplete trial set")
    arms: dict[str, list[dict]] = {name: [] for name in panel.ARMS}
    for case in cases:
        name = f"{case.index:03d}.json"
        if digest(packets / name) != hashes[name] or digest(generations / name) != outcomes[name]:
            raise ValueError("Captured input or output changed")
        for trial, record in zip(
            reader.unpack(case, packets / name), _load(generations / name), strict=True
        ):
            arms[trial.arm].append(_score(trial, record, selected))
    return {
        "development_only": True,
        "release_rate": None,
        "review_seconds": None,
        "currency_cost": None,
        "retries": 0,
        "groups": len(cases),
        "reader": "receipt selection" if selected else "direct",
        "manifest": info,
        "results_sha256": digest(generations / "receipt.json"),
        "arms": {arm: _aggregate(rows) for arm, rows in arms.items()},
        "paired": {
            f"{arm}_vs_{control}": _paired(arms[arm], arms[control])
            for arm in ["memory", "progressive"]
            for control in ["off", "history"]
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packets", type=Path)
    parser.add_argument("generations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    store(args.output, report(args.packets, args.generations))
