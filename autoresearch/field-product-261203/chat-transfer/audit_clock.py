"""Compare no-hint reader prompts with and without a historical recall clock."""

import json
from collections import Counter
from pathlib import Path

from gluomem.client.models import RecallResponse
from gluomem.context.evidence_selection import EvidenceCandidate, pack_evidence
from paired_economics import reader_digest, rows

from gluomem_bench.optimization.chrono_gluo import build_runtime

HERE = Path(__file__).resolve().parent
LIVE = HERE / "live"


def main():
    panel = json.loads((HERE / "panel.json").read_bytes())
    questions = {s["id"]: s for h in panel["histories"] for s in h["steps"] if s["op"] == "ask"}
    prior = {
        r["id"]: r["text"] for r in rows(LIVE / "packets.jsonl") if r["arm"] == "source_no_hints"
    }
    recorded = rows(LIVE / "source-hybrid-native.jsonl")
    assert set(questions) == set(prior) == {r["id"] for r in recorded}
    comparisons = {}
    for row in recorded:
        case = row["id"]
        response = RecallResponse.model_validate(row["response"])
        packed = pack_evidence(
            [
                EvidenceCandidate(hit.frame.id, source, event_time=hit.frame.event_time)
                for hit in response.hits
                for source in hit.sources
            ],
            max_bytes=1536,
        )
        before = reader_digest(questions[case], prior[case])
        matched = reader_digest(questions[case], packed.rendered)
        comparisons[case] = {
            "prior": before,
            "time_matched": matched,
            "recall_as_of": questions[case]["time"],
            "rows": len(packed.candidates),
        }
    config, _, _ = build_runtime("none")
    retention = {"episode_ttl_days": config.lifecycle.episode_ttl_days, "arms": {}}
    writes = rows(LIVE / "writes.jsonl")
    for arm in ("incumbent", "source_first"):
        frames = [frame for row in writes if row["arm"] == arm for frame in row["result"]["frames"]]
        retention["arms"][arm] = {
            "frames": len(frames),
            "kinds": Counter(f["kind"] for f in frames),
            "created_dates": sorted({f["created_at"][:10] for f in frames}),
            "episode_expiry_dates": sorted(
                {f["expires_at"][:10] for f in frames if f["kind"] == "episode" and f["expires_at"]}
            ),
        }
    changed = [
        case for case, hashes in comparisons.items() if hashes["prior"] != hashes["time_matched"]
    ]
    score = json.loads((LIVE / "scores.json").read_bytes())["arms"]["source_no_hints"]
    report = {
        "checked_reader_inputs": len(comparisons),
        "changed_reader_inputs": changed,
        "hashes": comparisons,
        "retention": retention,
        "prior_and_time_matched_scores": {
            kind: score[kind] for kind in ("action", "mention", "null")
        },
        "new_provider_calls": 0,
        "new_spend_usd": 0,
    }
    if changed:
        raise RuntimeError(f"Changed reader inputs require scored replay: {changed}")
    out = HERE / "clock-audit.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: val for key, val in report.items() if key != "hashes"}, indent=2))


if __name__ == "__main__":
    main()
