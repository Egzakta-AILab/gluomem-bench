import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from gluomem_bench.optimization import recover
from gluomem_bench.optimization.campaign import manifest, serial
from gluomem_bench.optimization.confirmation import _read_winner
from gluomem_bench.optimization.discovery_loop import MANUAL_BASELINE, run_sweep


@pytest.fixture
def interrupted(tmp_path):
    directory = tmp_path / "interrupted"
    directory.mkdir()
    settings = SimpleNamespace(
        stage="sweep",
        run=None,
        seed=7,
        profile="pilot",
        cap_usd=None,
        writer_fixture=None,
        workload_dir=None,
        winner=None,
    )
    conf = manifest(settings)
    (directory / "manifest.json").write_text(json.dumps(conf), encoding="utf-8")
    rows = []
    expected = run_sweep(attempts=conf["attempts"], seed=settings.seed, on_trace=rows.append)
    (directory / "evaluations.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return directory, expected


def test_recovers_committed_winner_despite_truncated_tail(interrupted, tmp_path):
    directory, expected = interrupted
    with (directory / "evaluations.jsonl").open("a", encoding="utf-8") as trace:
        trace.write('{"iteration":9,"candidate":')
    result = recover.recover_retrieval(directory)
    assert result["partial"] is True
    assert result["recovery"]["ignored_unterminated_tail"] is True
    assert result["recovery"]["verified_evaluations"] == 8
    assert result["search"]["winner"].policy == expected.winner.policy
    assert result["search"]["winner"].fitness == expected.winner.fitness
    assert "dev" not in result
    output = tmp_path / "partial.json"
    output.write_text(json.dumps(result, default=serial), encoding="utf-8")
    assert _read_winner(output)[0] == expected.winner.policy


def test_invalid_duplicate_and_uncommitted_rows_cannot_replace_manual(interrupted):
    directory, _ = interrupted
    trace = (directory / "evaluations.jsonl").read_text(encoding="utf-8")
    last_candidate = json.loads(trace.splitlines()[-1])
    last_candidate["iteration"] = 3
    (directory / "evaluations.jsonl").write_text(
        '{"iteration":1,"status":"invalid","fitness":999}\n'
        '{"iteration":2,"status":"duplicate","fitness":999}\n' + json.dumps(last_candidate),
        encoding="utf-8",
    )
    result = recover.recover_retrieval(directory)
    assert result["recovery"]["verified_evaluations"] == 0
    assert result["recovery"]["selected_from"] == "manual_baseline"
    assert asdict(result["search"]["winner"].policy) == asdict(MANUAL_BASELINE)


def test_requires_both_verified_lanes_and_identical_input_fingerprints(interrupted):
    directory, _ = interrupted
    trace = directory / "evaluations.jsonl"
    rows = [json.loads(row) for row in trace.read_text(encoding="utf-8").splitlines()]
    del rows[0]["objectives"]["stress"]
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be verified"):
        recover.recover_retrieval(directory)
    path = directory / "manifest.json"
    conf = json.loads(path.read_text(encoding="utf-8"))
    key = next(name for name in conf["sha256"] if name.endswith("train_expected.json"))
    conf["sha256"][key] = "old hash"
    path.write_text(json.dumps(conf), encoding="utf-8")
    with pytest.raises(ValueError, match="Fingerprint mismatch"):
        recover.recover_retrieval(directory)


def test_cli_refuses_to_overwrite_existing_output(interrupted, tmp_path, monkeypatch):
    directory, _ = interrupted
    path = tmp_path / "partial.json"
    path.write_text("keep me", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["recover", str(directory), "--out", str(path)])
    with pytest.raises(SystemExit) as error:
        recover.main()
    assert error.value.code == 2
    assert path.read_text(encoding="utf-8") == "keep me"
