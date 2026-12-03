"""Measure where annotated evidence is lost between lexical ranking and 4 KiB packing."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from . import campaign
from .fresh_lookup_panel import fresh_panel
from .multitask_controls import has_annotated_support
from .multitask_live import SEED, dated_units, digest
from .multitask_search import RetrievedEvidence, _History, _Request


def diagnose(cases, trials):
    observed = {row["example"]: row for row in trials if row["arm"] == "four"}
    groups = defaultdict(list)
    for c in cases:
        if not has_annotated_support(c):
            continue
        units = dated_units(c)
        request = _Request(c.query, _History(units))
        selected, used = request.pack(SEED.program, 4096)
        packet = RetrievedEvidence(selected, used)
        actual = observed[c.id]
        if digest(packet.text) != actual["packet_sha256"]:
            raise ValueError("Offline packet differs from the actual 4 KiB reader packet")
        ids = set(c.support_ids)
        ranks = {units[i].id: rank for rank, (i, _) in enumerate(request.rank(0), 1)}
        support = [u for u in units if u.id in ids]
        if len(support) != len(ids):
            raise ValueError("Unresolved or ambiguous source annotations")
        rows = {
            "fits_alone": sum(len(u.text.encode("utf-8")) + 1 for u in support) <= 4096,
            "packed": ids <= set(packet.ids),
            "all_match_query": ids <= ranks.keys(),
            **{
                f"all_top_{k}": all(ranks.get(i, float("inf")) <= k for i in ids)
                for k in (5, 20, 100)
            },
        }
        groups[c.dataset].append(rows)
        groups["all"].append(rows)
    return {
        family: {
            "cases": len(rows),
            **{k: sum(r[k] for r in rows) for k in rows[0]},
            "in_top20_and_fit_but_incomplete_packet": sum(
                r["all_top_20"] and r["fits_alone"] and not r["packed"] for r in rows
            ),
            "not_in_top20_among_incomplete": sum(
                not r["all_top_20"] and not r["packed"] for r in rows
            ),
        }
        for family, rows in groups.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, action="append", required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--fixed", type=Path, required=True)
    args = p.parse_args()
    cases = fresh_panel(args.data_dir, args.prior / "manifest.json")
    trials = [
        json.loads(s)
        for s in (args.fixed / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    campaign.write_json(args.fixed / "rank-diagnostic.json", diagnose(cases, trials))


if __name__ == "__main__":
    main()
