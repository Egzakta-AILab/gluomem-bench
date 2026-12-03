"""Select and evaluate an offline router using matched, measured reader outcomes."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path

from . import campaign
from .efficient_reader import ARMS
from .multitask_data import load_multitask_data
from .multitask_live import digest, key, select_panel
from .multitask_objective import TaskKey, objective
from .multitask_search import _terms

BASE = "seed4k"
GRID = (0.2, 0.4, 0.6, 0.8)


@dataclass(frozen=True)
class Observation:
    grade: dict
    tokens: int
    micros: int


def coverage(query: str, packet: str) -> float:
    terms = {term for term in _terms(query) if len(term) >= 3}
    return len(terms & set(_terms(packet))) / len(terms) if terms else 1.0


def measure(outcomes: dict[str, dict[TaskKey, Observation]], routes: dict[TaskKey, str]) -> dict:
    selected = {item: outcomes[arm][item] for item, arm in routes.items()}
    return {
        "quality": objective(tuple(routes), {item: obs.grade for item, obs in selected.items()}),
        "reader_tokens": sum(obs.tokens for obs in selected.values()),
        "reader_micros": sum(obs.micros for obs in selected.values()),
        "routes": dict(Counter(routes.values())),
    }


def qualifies(result: dict, baseline: dict) -> bool:
    quality, seed = result["quality"], baseline["quality"]
    return (
        not quality["missing"]
        and not seed["missing"]
        and quality["fitness"] >= seed["fitness"]
        and all(
            quality["datasets"][dataset] >= score - 0.05
            for dataset, score in seed["datasets"].items()
        )
        and 10 * result["reader_tokens"] <= 9 * baseline["reader_tokens"]
        and result["reader_micros"] < baseline["reader_micros"]
    )


def replay(outcomes, features, affordable, policy):
    if "fixed" in policy:
        routes = dict.fromkeys(features, policy["fixed"])
    else:
        routes = {
            item: BASE if score < policy["threshold"] else affordable
            for item, score in features.items()
        }
    return measure(outcomes, routes)


def train(outcomes, features, affordable):
    baseline = replay(outcomes, features, affordable, {"fixed": BASE})
    fixed = replay(outcomes, features, affordable, {"fixed": affordable})
    trials = []
    for threshold in GRID:
        policy = {"threshold": threshold}
        report = replay(outcomes, features, affordable, policy)
        balanced = all(
            10 * report["routes"].get(arm, 0) >= len(features) for arm in (BASE, affordable)
        )
        eligible = (
            balanced
            and qualifies(report, baseline)
            and report["quality"]["fitness"] >= fixed["quality"]["fitness"] + 0.01
        )
        trials.append({"policy": policy, "eligible": eligible, "result": report})
    selected = max(
        (entry for entry in trials if entry["eligible"]),
        key=lambda entry: (
            entry["result"]["quality"]["fitness"],
            -entry["result"]["reader_tokens"],
            -entry["policy"]["threshold"],
        ),
        default=None,
    )
    fallback = affordable if qualifies(fixed, baseline) else BASE
    return {
        "policy": selected["policy"] if selected else {"fixed": fallback},
        "fixed": {BASE: baseline, affordable: fixed},
        "thresholds": trials,
    }


def observations(source, ledger, manifest, panel, split, affordable):
    arms = (BASE, affordable)
    cases = {f"{split}/{case.dataset}/{case.id}": key(case) for case in panel}
    if len(cases) != len(panel):
        raise ValueError("Reader ledger identifiers are ambiguous")
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        ledger_rows = db.execute(
            """SELECT stage, case_id, candidate_hash, prompt, completion, actual
               FROM optimization_usage JOIN calls USING (id)
               WHERE run=? AND case_id LIKE ? AND stage IN (?, ?)""",
            (manifest["run"], split + "/%", *(f"joint.answer.{arm}" for arm in arms)),
        ).fetchall()
    usage = {}
    for stage, case_tag, signature, prompt, completion, micros in ledger_rows:
        arm = stage.rsplit(".", 1)[1]
        entry = (arm, cases[case_tag])
        if entry in usage or any(value is None for value in (prompt, completion, micros)):
            raise ValueError(f"Duplicate or unsettled reader receipt for {split}/{arm}")
        usage[entry] = (signature, prompt + completion, micros)
    grades = {arm: {} for arm in arms}
    split_marker = re.compile(rb'"split"\s*:\s*"' + split.encode() + rb'"')
    for raw in (source / "trials.jsonl").read_bytes().splitlines():
        if not split_marker.search(raw):
            continue
        row = json.loads(raw)
        arm = row.get("arm")
        if row["split"] != split or arm not in arms:
            continue
        item = TaskKey(**{field: row[field] for field in TaskKey.__dataclass_fields__})
        signature, tokens, micros = usage[arm, item]
        if item in grades[arm] or row["candidate"] != signature or row["value"] is None:
            raise ValueError(f"Duplicate, mismatched, or ungraded outcome for {split}/{arm}")
        grades[arm][item] = Observation(row, tokens, micros)
    if any(set(grades[arm]) != set(cases.values()) for arm in arms):
        raise ValueError(f"Incomplete paired outcomes on {split}")
    if any(
        grades[BASE][item].grade["protocol"] != grades[affordable][item].grade["protocol"]
        for item in cases.values()
    ):
        raise ValueError(f"Grading protocol drift between arms on {split}")
    return grades


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "dev"))
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ledger", type=Path, default=campaign.DEFAULT_LEDGER)
    parser.add_argument("--data-dir", action="append", required=True, type=Path)
    args = parser.parse_args()
    source_manifest = (args.source / "manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(source_manifest)
    finalists = json.loads((args.source / "frozen.json").read_text(encoding="utf-8"))
    affordable = finalists["selected"][0]
    if affordable not in finalists["eligible"]:
        raise ValueError("No affordable training-selected first finalist")
    if (
        ARMS[affordable].byte_cap != manifest["options"][affordable]["byte_cap"]
        or ARMS[affordable].excerpt != manifest["options"][affordable]["excerpt"]
    ):
        raise ValueError("Affordable packet configuration differs from measured arm")
    receipt_key = dict(
        source_run=manifest["run"], manifest_sha256=digest(source_manifest), affordable=affordable
    )
    args.out.mkdir(exist_ok=True, parents=True)
    frozen_path = args.out / "train.json"
    if args.split == "dev":
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if any(frozen[name] != value for name, value in receipt_key.items()):
            raise ValueError("Development replay does not match the frozen TRAIN selection")

    data = load_multitask_data(args.data_dir, per_task=24, beam_histories=20, prefer_support=False)
    panel = select_panel(data.samples, args.split, 12 if args.split == "train" else 16)
    if [asdict(key(case)) for case in panel] != manifest[args.split]:
        raise ValueError("Dataset roster does not match the measured panel")
    outcomes = observations(args.source, args.ledger, manifest, panel, args.split, affordable)
    features = {}
    arm = ARMS[affordable]
    for case in panel:
        item = key(case)
        packet = arm.evidence(case, arm.candidate.program)
        if digest(packet.text) != outcomes[affordable][item].grade["packet_sha256"]:
            raise ValueError("Reconstructed affordable evidence differs from the measured call")
        features[item] = coverage(case.query, packet.text)

    if args.split == "train":
        result = train(outcomes, features, affordable)
    else:
        policy = frozen["policy"]
        baseline = replay(outcomes, features, affordable, {"fixed": BASE})
        fixed = replay(outcomes, features, affordable, {"fixed": affordable})
        selected = replay(outcomes, features, affordable, policy)
        result = {
            "policy": policy,
            "fixed": {BASE: baseline, affordable: fixed},
            "selected": selected,
            "qualifies": qualifies(selected, baseline),
        }
    destination = args.out / f"{args.split}.json"
    with destination.open("x", encoding="utf-8") as output:
        json.dump({**receipt_key, **result}, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
