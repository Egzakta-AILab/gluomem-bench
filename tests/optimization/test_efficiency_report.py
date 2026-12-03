import json
import sqlite3
from contextlib import closing

from gluomem_bench.optimization.efficiency_report import replay
from gluomem_bench.optimization.multitask_live_report import signature


def test_replay_attributes_shared_hashes_by_arm_and_counts_missing(tmp_path):
    current, historical = tmp_path / "current", tmp_path / "prior"
    current.mkdir()
    historical.mkdir()
    key = dict(dataset="locomo", task="temporal", group="g1", example="1")
    seed, manual = dict(instructions="seed"), dict(instructions="manual")
    seed_hash, manual_hash = signature(seed), signature(manual)

    def write(directory, file, value):
        (directory / file).write_text(json.dumps(value), encoding="utf-8")

    def grade(digest, value, **extras):
        return dict(
            key,
            candidate=digest,
            split="dev",
            value=value,
            metric="accuracy",
            protocol="v1",
            status="scored",
            **extras,
        )

    write(historical, "frozen.json", dict(seed=seed, manual=manual))
    write(historical, "manifest.json", dict(run="prior", dev=[key]))
    write(current, "manifest.json", dict(run="current", dev=[key]))
    write(current, "frozen.json", dict(arms=["seed4k", "budget2k", "pending"]))
    for directory, lines in [
        (historical, [grade(seed_hash, 0), grade(manual_hash, 1)]),
        (current, [grade(seed_hash, 0, arm="seed4k"), grade(seed_hash, 1, arm="budget2k")]),
    ]:
        (directory / "trials.jsonl").write_text(
            "\n".join(map(json.dumps, lines)) + "\n", encoding="utf-8"
        )
    ledger = tmp_path / "ledger.db"
    with closing(sqlite3.connect(ledger)) as db, db:
        db.executescript("""
            CREATE TABLE calls(id INTEGER, actual INTEGER, held INTEGER,
                               prompt INTEGER, completion INTEGER);
            CREATE TABLE optimization_usage(id INTEGER, run TEXT, stage TEXT, case_id TEXT,
                                            candidate_hash TEXT, elapsed_ms INTEGER,
                                            accounting TEXT);
            CREATE TABLE optimization_runs(run TEXT, cap INTEGER);
            INSERT INTO optimization_runs VALUES ('current', 10000);
            INSERT INTO calls VALUES (1, 500, 900, 1000, 30), (2, 250, 900, 500, 30),
                                     (3, NULL, 900, NULL, NULL);
        """)
        db.executemany(
            "INSERT INTO optimization_usage VALUES (?, 'current', ?, 'dev/locomo/1', ?, ?, ?)",
            [
                (1, "joint.answer.seed4k", seed_hash, 400, "provider_receipt"),
                (2, "joint.answer.budget2k", seed_hash, 300, "provider_receipt"),
                (3, "joint.answer.pending", seed_hash, None, None),
            ],
        )

    report = replay(current, ledger, historical)

    assert report["historical_dev_controls"]["manual"]["candidate_sha256"] == manual_hash
    dev = report["splits"]["dev"]
    assert dev["arms"]["seed4k"]["ledger"]["total"]["input_tokens"] == 1000
    budget = dev["arms"]["budget2k"]["ledger"]["by_stage"]["joint.answer.budget2k"]
    assert budget["input_tokens"] == 500
    assert budget["provider_receipt_usd"] == 0.00025
    assert budget["latency"] == {"p50_ms": 300, "p95_ms": 300}
    assert dev["arms"]["pending"]["quality"]["missing"] == 1
    assert dev["paired_quality"]["fresh_seed4k"]["budget2k"]["overall"]["wins"] == 1
    assert dev["paired_quality"]["prior_manual"]["pending"]["overall"]["baseline_only"] == 1
    assert report["budget"]["run"]["available_usd"] == 0.00835
