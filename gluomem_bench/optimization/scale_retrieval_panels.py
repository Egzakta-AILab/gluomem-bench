"""Deterministic public partition and prior-exposure audit for scale retrieval."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256

from . import campaign
from .multitask_data import load_multitask_data
from .multitask_live import SOURCES, key
from .scaled_panels import _question
from .unified_public import BENCH, ROOTS

OUT = BENCH / "autoresearch/scale-261203/retrieval"
VERSION = "scale-retrieval-v1"


def order(*parts):
    return sha256("/".join((VERSION, *parts)).encode()).hexdigest()


def load():
    corpus = load_multitask_data(ROOTS, per_task=10000, prefer_support=False)
    return tuple(c for c in corpus.samples if c.dataset in SOURCES), corpus.inventory


def historical_ids(cases, *, hosted_only=False):
    """Exclude literal string IDs appearing in existing campaign artifacts."""
    known = {c.id for c in cases}
    probes = [
        BENCH / "autoresearch",
        BENCH / "docs/research",
        BENCH.parent / "tmp/memory-iteration-20261203",
        BENCH.parent / "tmp/deepseek-suite-50",
    ]
    seen = set()
    files = 0
    for root in probes:
        for path in sorted(root.rglob("*")):
            if path.suffix not in (".json", ".jsonl", ".tsv", ".md", ".csv"):
                continue
            if "scale-261203" in path.parts or "data" in path.parts or "fixtures" in path.parts:
                continue
            if (
                hosted_only
                and not any(
                    mark in path.name.lower()
                    for mark in ("request", "score", "grade", "trial", "plan")
                )
                and not any(
                    mark in path.parts
                    for mark in ("live", "recovery", "native-comparison", "confirmation")
                )
            ):
                continue
            if hosted_only and any(
                mark in path.parts
                for mark in ("search", "evidence", "proxy", "decision-transfer-261203")
            ):
                continue
            content = path.read_text(encoding="utf-8-sig", errors="replace")
            files += 1
            # Decode JSON string literals to distinguish IDs from their prefixes.
            import re

            seen.update(known.intersection(re.findall(r'"([^"\r\n]+)"', content)))
            if path.suffix in (".tsv", ".csv", ".md"):
                seen.update(known.intersection(re.split(r"[\s,|`]+", content)))
    return seen, files


def choose(rows, count, label, used):
    task_counts, group_counts = Counter(), Counter()
    remaining = [(c, _question(c), order(label, c.dataset, c.task, c.id)) for c in rows]
    chosen = []
    for _ in range(count):
        item = min(
            (r for r in remaining if r[1] not in used),
            key=lambda r: (task_counts[r[0].task], group_counts[r[0].group], r[2]),
            default=None,
        )
        if item is None:
            break
        case, q, _ = item
        chosen.append(case)
        used.add(q)
        task_counts[case.task] += 1
        group_counts[case.group] += 1
    return chosen


def describe(rows):
    strata = defaultdict(list)
    for row in rows:
        strata[(row.dataset, row.task)].append(row)
    return [
        {
            "dataset": d,
            "task": t,
            "questions": len(v),
            "groups": len({c.group for c in v}),
            "histories": len({id(c.units) for c in v}),
        }
        for (d, t), v in sorted(strata.items())
    ]


def panels(cases):
    all_prior, all_files = historical_ids(cases)
    prior, files = historical_ids(cases, hosted_only=True)
    prior_questions = {_question(c) for c in cases if c.id in prior}
    used = set()
    result = defaultdict(list)
    for family in SOURCES:
        sources = [c for c in cases if c.dataset == family]
        eligible = [
            c for c in sources if c.id not in prior and _question(c) not in used | prior_questions
        ]
        unseen = Counter(c.group for c in eligible)
        all_groups = Counter(c.group for c in sources)
        ranked = sorted(
            unseen,
            key=lambda g: (
                all_groups[g] < 2,
                -min(unseen[g], 10),
                order(family, g),
            ),
        )
        n_group = {
            "locomo": 2,
            "longmemeval_s_disjoint": 65,
            "beam_128k": 4,
            "memoryagentbench": 6,
        }[family]
        held = set(ranked[:n_group])
        if len(held) < n_group:
            held.update(
                sorted(set(all_groups) - held, key=lambda g: order("backup", family, g))[
                    : n_group - len(held)
                ]
            )
        final = choose((c for c in eligible if c.group in held), 48, "final", used)
        result["confirmation"].extend(final)
        # Transfer includes all remaining admissible questions in the frozen held histories.
        result["transfer"].extend(
            c for c in sources if c.group in held and _question(c) not in used
        )
        train = [c for c in sources if c.group not in held and _question(c) not in used]
        # Public tuning is offline. Preserve all answerable annotated cases and a
        # broad balanced set with native answer text where turn IDs are absent.
        result["development"].extend(train)
    audit = {
        "existing_files_audited": all_files,
        "existing_ids": len(all_prior),
        "hosted_files_audited": files,
        "hosted_ids": len(prior),
        "confirmation_seen_in_any_local_artifact": sum(
            c.id in all_prior for c in result["confirmation"]
        ),
    }
    return result, audit


def main():
    cases, inventory = load()
    stages, audit = panels(cases)
    result = {
        "version": VERSION,
        "inventory": inventory,
        "prior": audit,
        "counts": {name: describe(rows) for name, rows in stages.items()},
        "panels": {name: [asdict(key(c)) for c in rows] for name, rows in stages.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    campaign.write_json(OUT / "roster.json", result)
    print(json.dumps(result["counts"]))


if __name__ == "__main__":
    main()
