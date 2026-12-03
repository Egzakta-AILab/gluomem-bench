"""Pair the frozen preference readers, packets and publisher-evidence interventions."""

from collections import Counter
from pathlib import Path

from gluomem_bench.optimization import campaign
from gluomem_bench.optimization.chrono_reader import read_json
from gluomem_bench.optimization.scale_transfer_live import paired

ROOT = Path(__file__).resolve().parent


def tables(name):
    arms = {}
    for r in read_json(ROOT / name / "answers.json"):
        if r["phase"] == "held":
            arms.setdefault(r["arm"], {})[r["id"]] = r
    return arms


def compare():
    readers = {}
    for mode, suffix in (("direct", ""), ("explained", "-explained")):
        readers[mode] = tables("persona" + suffix) | tables("persona-profile" + suffix)
    ids = set(readers["direct"]["empty"])
    if any(set(arm) != ids for mode in readers.values() for arm in mode.values()):
        raise ValueError("Reader and evidence comparisons require identical held question IDs")
    explanations = {
        arm: paired(readers["explained"][arm], table) for arm, table in readers["direct"].items()
    }
    interventions = {}
    for mode, arms in readers.items():
        interventions[mode] = {}
        for arm in ("lexical", "semantic", "compact", "profile"):
            counts = {}
            for case, row in arms[arm].items():
                group = "annotated_overlap" if row["coverage"] else "zero_annotated_overlap"
                count = counts.setdefault(group, Counter())
                gold = arms["oracle"][case]["value"]
                value = row["value"]
                count["questions"] += 1
                count["missing_either"] += gold is None or value is None
                if gold is not None and value is not None:
                    count[f"retrieved_{value}_publisher_{gold}"] += 1
            interventions[mode][arm] = {
                "publisher_minus_retrieved": paired(arms["oracle"], arms[arm]),
                "pooled_question_counts": counts,
            }
    return {"explained_minus_direct": explanations, "publisher_evidence": interventions}


if __name__ == "__main__":
    campaign.write_json(ROOT / "paired-analysis.json", compare())
