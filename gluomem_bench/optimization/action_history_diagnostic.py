"""Check explicit native historical views without sending any hosted requests."""

import argparse
import tempfile
from collections import Counter
from pathlib import Path

from . import action_transfer as trial
from . import campaign, chrono_gluo, decision_reader


def measure(fixture, destination):
    corpus = decision_reader.read(fixture / "holdout.json")
    labels = decision_reader.read(fixture / "holdout-gold.json")
    cfg, embedder, extractors = chrono_gluo.build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    if hasattr(embedder, "_load"):
        embedder._load()
    checks = []
    with tempfile.TemporaryDirectory(dir=destination.parent) as stores:
        for history in corpus["histories"]:
            hid = history["id"]
            roots = {}
            withdrawn = set()
            with chrono_gluo.GluoHistory(
                Path(stores) / f"{hid}.mind", cfg, embedder, extractors, history_id=hid
            ) as memory:
                for step in history["steps"]:
                    op = step["op"]
                    if op == "correct":
                        response = memory.apply(step)
                        roots[step["source"]] = [
                            entry["replacement_frame"]["id"]
                            for entry in response["corrections"]
                        ]
                        continue
                    if op != "ask":
                        memory.apply(step)
                        if op == "withdraw":
                            withdrawn.add(step["source"])
                        continue
                    gold = labels[step["id"]]
                    intent = gold["temporal_intent"]
                    if intent not in {"superseded_record", "withdrawn_record"}:
                        continue
                    explicit = memory.client.recall_evidence(
                        step["query"], subject=step.get("subject"), fields=step["fields"],
                        include_history=True, now_iso=step["time"], max_bytes=4096,
                    )
                    ordered_sources = {
                        item.source.event_id for item in explicit.candidates if item.historical
                    }
                    target_ids = gold["witness_ids"] if intent == "superseded_record" else withdrawn
                    lineage_sources = set()
                    missing_handles = 0
                    for source_id in target_ids:
                        for root in roots[source_id]:
                            try:
                                expanded = memory.client.expand_source(
                                    frame_id=root, token_budget=2000, include_history=True
                                )
                            except (KeyError, ValueError):
                                if intent != "withdrawn_record":
                                    raise
                                missing_handles += 1
                                continue
                            lineage_sources.update(
                                source["event_id"]
                                for version in expanded.version_lineage
                                if version["status"] == "superseded"
                                for source in version.get("sources", ())
                            )
                    checks.append({
                        "id": step["id"], "temporal_intent": intent,
                        "target_source_ids": sorted(target_ids),
                        "scoped_history_source_ids": sorted(ordered_sources),
                        "explicit_lineage_source_ids": sorted(lineage_sources),
                        "unavailable_saved_lineage_handles": missing_handles,
                    })
    counts = Counter()
    for row in checks:
        expected = set(row["target_source_ids"])
        historical = row["temporal_intent"] == "superseded_record"
        group = "historical" if historical else "withdrawn"
        counts[group + "_count"] += 1
        for field in ("scoped_history", "explicit_lineage"):
            found = set(row[field + "_source_ids"])
            success = expected <= found if historical else not (expected & found)
            counts[group + "_" + field + "_success"] += bool(success)
    campaign.write_json(destination, {
        "role": "local evaluator-controlled evidence diagnostic; no serving or hosted reader",
        "corpus_sha256": decision_reader.digest_file(fixture / "holdout.json"),
        "label_sha256": decision_reader.digest_file(fixture / "holdout-gold.json"),
        "methods": {
            "scoped_history": "Force include_history using only authored caller query/subject/fields.",
            "explicit_lineage": "Expand the evaluator-selected revision chain, using saved handles for withdrawal checks.",
        },
        "counts": dict(counts),
        "checks": checks,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    measure(args.fixture, trial.OUT / "stress" / "explicit-history-audit.json")


if __name__ == "__main__":
    main()
