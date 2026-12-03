import json
import sqlite3
import sys

from gluomem.config.app_config import load_config
from gluomem.llm.bootstrap import load_artifact

from gluomem_bench.optimization import campaign


def test_metered_cli_writer_sweep_and_reader_share_ledger(tmp_path, monkeypatch):
    ledger = tmp_path / "campaign.db"
    with sqlite3.connect(ledger) as db:
        db.execute(
            "CREATE TABLE calls(id INTEGER PRIMARY KEY, job, task, held, actual, prompt,completion)"
        )
    monkeypatch.setattr(campaign, "DEFAULT_LEDGER", ledger)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-teacher-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-student-key")

    def simulate(url, body, key):
        if url.startswith("https://api.openai.com/"):
            assert key == "synthetic-teacher-key"
            return {
                "model": campaign.TEACHER,
                "id": "test",
                "status": "completed",
                "usage": {
                    "input_tokens": 200,
                    "output_tokens": 30,
                    "input_tokens_details": {"cached_tokens": 5},
                },
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "Use the evidence faithfully."}
                        ],
                    }
                ],
            }
        assert key == "synthetic-student-key" and body["model"] == campaign.STUDENT
        return {
            "model": body["model"],
            "id": "test",
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"claims":[],"mode":"abstain"}'}}
            ],
            "usage": {"prompt_tokens": 15, "completion_tokens": 12, "cost": 0.00002},
        }

    monkeypatch.setattr(campaign, "post_json", simulate)
    for stage in ("sweep", "writer", "reader"):
        out = tmp_path / stage
        args = [stage, "--out", str(out), "--run", stage, "--cap-usd", "10"]
        if stage == "reader":
            monkeypatch.delenv("OPENAI_API_KEY")
            args.extend(("--winner", str(tmp_path / "sweep/result.json")))
        monkeypatch.setattr(sys, "argv", ["campaign", *args])
        campaign.main()
        assert (out / "result.json").is_file()
        assert (out / "evaluations.jsonl").stat().st_size > 0
    writer_usage = json.loads((tmp_path / "writer/usage.json").read_text())["run"]
    assert writer_usage["teacher"]["teacher_standard_estimate_usd"] > 0
    assert writer_usage["student"]["output_tokens"] > 0
    for arm in ("original", "manual", "gepa"):
        path = tmp_path / "writer/artifacts" / arm
        digest = json.loads((path / "manifest.json").read_text())["event_claims"]
        cfg = load_config(
            overrides={"dspy.model": "deepseek-flash", "dspy.tasks.event_claims.module": "predict"}
        )
        loaded = load_artifact(path, "event_claims", pins={"event_claims": digest}, cfg=cfg)
        report = json.loads((tmp_path / "writer/result.json").read_text())
        assert loaded.signature.instructions == report[arm]["instructions"]
    reader = json.loads((tmp_path / "reader/result.json").read_text())
    usage = json.loads((tmp_path / "reader/usage.json").read_text())
    assert reader["requests_planned"] == usage["run"]["student"]["requests"] == 85
