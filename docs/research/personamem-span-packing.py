"""Select one contiguous packing policy on previous personas, then test it once."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from importlib import import_module
from itertools import product
from pathlib import Path
from statistics import fmean

from gluomem_bench.optimization.campaign import write_json
from gluomem_bench.optimization.scaled_rank import BYTE_BUDGET, RankCache

transfer = import_module("personamem-v2-transfer")
HOLDOUT_SALT = "personamem-v2-span-final-v1"
ANCHORS = 20
RANKS = ("base", "random")
WINDOWS = {
    "right_pair": (0, 1),
    "left_pair": (-1, 0),
    "center_three": (-1, 0, 1),
    "right_three": (0, 1, 2),
}


def _span_packer(anchors, units, span):
    sizes = {unit.id: len(unit.text.encode("utf-8")) + 1 for unit in units}
    selected = set()
    budget = BYTE_BUDGET
    for anchor in anchors:
        ids = (str(int(anchor) + offset) for offset in span)
        add = {turn_id for turn_id in ids if turn_id in sizes and turn_id not in selected}
        cost = sum(sizes[turn_id] for turn_id in add)
        if cost <= budget:
            budget -= cost
            selected.update(add)
    for anchor in anchors:
        if anchor not in selected and sizes[anchor] <= budget:
            budget -= sizes[anchor]
            selected.add(anchor)
    return selected, BYTE_BUDGET - budget


def _score(cases, cache, policy, window=None):
    rows = []
    for case in cases:
        if window is None:
            packet = cache.packet(case, policy)
            selected, used = set(packet.ids), packet.bytes_used
        else:
            anchors = cache.candidate_ids(case, policy, limit=ANCHORS)
            selected, used = _span_packer(anchors, case.units, WINDOWS[window])
        if used > BYTE_BUDGET:
            raise ValueError("Selected snippet exceeds fixed packet limit")
        support = frozenset(case.support_ids)
        rows.append(
            {
                "full": int(support <= selected),
                "fraction": len(support & selected) / len(support),
                "bytes": used,
            }
        )
    return rows


def _summary(cases, rows):
    groups = defaultdict(list)
    for case, row in zip(cases, rows, strict=True):
        groups[case.group].append(row)
    macro = {
        field: fmean(fmean(row[field] for row in group) for group in groups.values())
        for field in rows[0]
    }
    return {
        "selection_score": 0.8 * macro["full"] + 0.2 * macro["fraction"],
        "persona_macro": macro,
        "micro": {field: fmean(row[field] for row in rows) for field in rows[0]},
        "complete_count": sum(row["full"] for row in rows),
    }


def _paired(rows, baseline):
    return {
        "gains": sum(a["full"] > b["full"] for a, b in zip(rows, baseline, strict=True)),
        "losses": sum(a["full"] < b["full"] for a, b in zip(rows, baseline, strict=True)),
    }


def _receipt(cases, files, impossible):
    return {
        "queries": len(cases),
        "personas": len({case.group for case in cases}),
        "roster_sha256": transfer._hash(json.dumps([case.id for case in cases]).encode()),
        "unpackable": len(impossible),
        "files": files,
    }


def run(data, frozen_rank, out):
    ranks, rank_receipt = transfer._policies(frozen_rank)
    dev, dev_impossible, dev_files = transfer._load(data)
    dev_groups = {case.group for case in dev}
    dev_cache = RankCache(dev)
    candidates = []
    for rank, window in product(RANKS, WINDOWS):
        candidate = {"rank": rank, "window": window}
        rows = _score(dev, dev_cache, ranks[rank], window)
        candidates.append({"policy": candidate, **_summary(dev, rows)})
    dev_controls = {rank: _summary(dev, _score(dev, dev_cache, ranks[rank])) for rank in RANKS}
    selected = max(candidates, key=lambda row: row["selection_score"])["policy"]
    hold_roster, _ = transfer._selected(
        data / "benchmark.csv",
        excluded=dev_groups,
        salt=HOLDOUT_SALT,
    )
    hold_hash = transfer._hash(json.dumps([str(index) for index, _ in hold_roster]).encode())
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "personamem-span-packing-freeze.json",
        {
            "revision": transfer.REVISION,
            "frozen_rank_manifest": rank_receipt,
            "byte_budget": BYTE_BUDGET,
            "anchor_count": ANCHORS,
            "windows": WINDOWS,
            "development": _receipt(dev, dev_files, dev_impossible),
            "dev_controls": dev_controls,
            "dev_candidates": candidates,
            "selected": selected,
            "frozen_holdout_roster_sha256": hold_hash,
        },
    )
    held, impossible, files = transfer._load(data, excluded=dev_groups, salt=HOLDOUT_SALT)
    if {case.group for case in held} & dev_groups or (set(files) & set(dev_files)) != {
        transfer.INDEX
    }:
        raise ValueError("Development and unseen PersonaMem groups or histories overlap")
    receipt = _receipt(held, files, impossible)
    if receipt["roster_sha256"] != hold_hash:
        raise ValueError("Read roster differs from the frozen holdout roster")
    cache = RankCache(held)
    controls = {rank: _score(held, cache, ranks[rank]) for rank in RANKS}
    rows = _score(held, cache, ranks[selected["rank"]], selected["window"])
    write_json(
        out / "personamem-span-packing-results.json",
        {
            "holdout": receipt,
            "selected": selected,
            "policy": _summary(held, rows),
            "controls": {rank: _summary(held, results) for rank, results in controls.items()},
            "complete_paired": {rank: _paired(rows, results) for rank, results in controls.items()},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--frozen-policies", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list-downloads", action="store_true")
    args = parser.parse_args()
    if args.list_downloads:
        benchmark = args.data / "benchmark.csv"
        dev, _ = transfer._selected(benchmark)
        excluded = {row["persona_id"] for _, row in dev}
        held, _ = transfer._selected(benchmark, excluded=excluded, salt=HOLDOUT_SALT)
        for name in sorted({row["chat_history_32k_link"] for _, row in held}):
            print(f"{transfer.URL}/{name}")
    elif args.frozen_policies is None or args.out is None:
        parser.error("--frozen-policies and --out are required for the retrieval run")
    else:
        run(args.data, args.frozen_policies, args.out)
