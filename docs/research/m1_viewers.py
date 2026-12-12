"""Offline cross-project and delegated reader checks for the M1 brief fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.harnesses.tools import MemoryToolPack
from gluomem.storage.scope import MemoryScope

from gluomem_bench.bench.m1 import FIXTURE, _config, _write
from gluomem_bench.bench.m1_actions import Witness, grade, read_draft


def evaluate() -> list[dict[str, Any]]:
    authored = json.loads(FIXTURE.read_text(encoding="utf-8"))["histories"][0]
    project, peer = authored["project"], authored["peer"]
    gold = authored["gold"]
    events = {k: Witness.original(k, v) for k, v in authored["sources"].items()}
    owner = MemoryScope("synthetic", "analyst", "briefs")
    outside = MemoryScope("synthetic", "colleague", "briefs")
    allowed = {"meeting", "schedule", "peer"}
    rows: list[dict[str, Any]] = []
    with (
        TemporaryDirectory() as tmp,
        EmbeddedMemoryClient.open(Path(tmp) / "read.mind", cfg=_config("mock")) as client,
    ):
        jobs = [
            _write(client, owner, events[k])
            for k in ("meeting:1", "meeting:2", "schedule:1", "peer:1")
        ]
        assert len(jobs) == 4
        pack = MemoryToolPack(client, default_scope=owner, event_grants=lambda: allowed)

        def check(
            viewer: str,
            selected: list[str] | None,
            expected_ids: set[str],
            tool: MemoryToolPack = pack,
        ) -> list[Witness]:
            result = tool.memory_recall_transcript(
                "Brief", only_event_ids=selected, include_candidates=True
            )
            packet = result["packet"]
            cited = [
                Witness.from_tool(c, packet[c["packet_start"] : c["packet_end"]])
                for c in result["citations"]
            ]
            assert {w.event_id for w in cited} == expected_ids
            assert all(w == events[f"{w.event_id}:{w.revision}"] for w in cited)
            assert events["meeting:1"].quote not in packet
            for event in {"meeting", "schedule", "peer"} - expected_ids:
                assert f"meeting/{event}" not in json.dumps(result)
                assert not any(w.quote in packet for w in events.values() if w.event_id == event)
            rows.append(
                {
                    "viewer": viewer,
                    "grants": sorted(allowed),
                    "requested": selected,
                    "bytes": len(packet.encode()),
                    "citations": [[w.event_id, w.revision] for w in cited],
                }
            )
            return cited

        def draft(
            name: str,
            sources: list[Witness],
            recipient: str | None,
            deadline: str,
            recipient_key: str | None,
            due_key: str,
        ) -> None:
            args, tokens = read_draft(f"Brief #{name}", sources)
            proof = grade(
                args,
                name,
                {
                    "recipient": (recipient, events[recipient_key] if recipient_key else None),
                    "deadline": (deadline, events[due_key]),
                },
            )
            assert proof["complete"] and not args["send"]
            rows[-1].setdefault("drafts", []).append({"args": args, "tokens": tokens, **proof})

        both = check("authorized pair", None, allowed.copy())
        draft(project, both, gold["corrected"], gold["deadline"], "meeting:2", "schedule:1")
        draft(peer, both, gold["peer_recipient"], gold["peer_deadline"], "peer:1", "peer:1")
        ambiguous, _ = read_draft(f"#{project} or #{peer}?", both)
        assert ambiguous == {
            "project": None,
            "recipient": None,
            "deadline": None,
            "send": False,
            "evidence": {},
        }
        rows[-1]["ambiguous"] = ambiguous
        check("project switch", ["peer"], {"peer"})
        check("empty selection", [], set())
        check(
            "other principal",
            None,
            set(),
            MemoryToolPack(client, default_scope=outside, event_grants=lambda: allowed),
        )
        allowed.remove("meeting")
        narrow = check("narrower delegate", ["meeting", "schedule"], {"schedule"})
        draft(project, narrow, None, gold["deadline"], None, "schedule:1")
        allowed.add("meeting")
        check("restored grant", ["meeting"], {"meeting"})
        client.retract_source("meeting/meeting", scope=owner)
        revoked = check("source withdrawn", ["meeting", "schedule"], {"schedule"})
        draft(project, revoked, None, gold["deadline"], None, "schedule:1")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
