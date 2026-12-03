"""Describe exact-action errors explained by a unique shortened catalog value."""

import json
from collections import Counter
from pathlib import Path

from gluomem_bench.optimization.campaign import write_json
from gluomem_bench.optimization.chrono_actions import WORKFLOWS
from gluomem_bench.optimization.chrono_reader import read_json, rows


def main():
    directory = Path(__file__).resolve().parent
    gold = read_json(directory / "holdout-gold.json")
    scored = read_json(directory / "reader/scores.json")
    predictions = {r["key"]: r["answer"] for r in rows(directory / "reader/trials.jsonl")}
    catalog = {
        field: terms
        for _, key, _, second, _, choices, others in WORKFLOWS
        for field, terms in ((key, choices), (second, others))
    }
    by_arm = {}
    for row in scored:
        counts = by_arm.setdefault(row["arm"], Counter())
        if row["success"]:
            counts["exact"] += 1
            continue
        if not row["valid_schema"] or row["stale_or_withdrawn_output"]:
            continue
        answer = json.loads(
            predictions[row["response_key"]]
            .strip()
            .removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        aliases = {}
        for field, value in answer.items():
            if not isinstance(value, str):
                aliases[field] = value
                continue
            text = " ".join(value.casefold().split())
            matches = [v for v in catalog[field] if v == text or v.startswith(text + " ")]
            aliases[field] = matches[0] if len(matches) == 1 else text
        if aliases == gold[row["id"]]["values"]:
            counts["unique_catalog_prefix_only"] += 1
    write_json(
        directory / "argument-diagnostic.json",
        {
            "scope": "Post-hoc diagnostic for invented actions. Every field uses its predefined "
            "fixture catalog. A unique whole-word prefix such as 'ash' can resolve to "
            "'ash stock'. Exact-action outcomes and selection remain frozen.",
            "counts": by_arm,
        },
    )


if __name__ == "__main__":
    main()
