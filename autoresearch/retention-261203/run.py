"""Measure source-backed retention using native embedded SQLite recall."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import AppConfig
from gluomem.embedding.providers import MockEmbedder
from gluomem.llm import FakeExtractors
from gluomem.storage.scope import MemoryScope

ANCHOR = datetime(2035, 1, 1, tzinfo=UTC)
OTHER = MemoryScope("other")
CASES = {
    "direct": (
        "standing",
        "Meeting notes should use bullet points.",
        "How should I format meeting notes?",
    ),
    "mixed": (
        "standing",
        "Keep invoice amounts in euros.",
        "Which currency should I use for invoice amounts?",
    ),
    "correction": (
        "standing",
        "Schedule team demos on Tuesday.",
        "When should I schedule team demos?",
    ),
    "withdrawal": ("standing", "Address me as Sparrow.", "What name should you address me by?"),
    "revoked_source": (
        "standing",
        "Put draft diagrams in the Design inbox.",
        "Where should draft diagrams go?",
    ),
    "short": (
        "short",
        "For this week's launch summary, use orange headings.",
        "What color headings should this week's launch summary use?",
    ),
    "oneoff": (
        "oneoff",
        "For this export only, please use TSV.",
        "What format should I use for the export?",
    ),
    "ambiguous": (
        "ambiguous",
        "Maybe try a serif font for the proposal.",
        "Which font should I use for the proposal?",
    ),
    "unconfirmed": (
        "standing",
        "By default use kilometers for route distances.",
        "What is the default unit for route distances?",
    ),
}
CONFIRMED = ("direct", "mixed", "correction", "withdrawal", "revoked_source")
DAYS = (30, 91, 180)


def at(day):
    return ANCHOR + timedelta(days=day)


def add(client, event_id, content, *, day=0, **kwargs):
    return client.ingest_event(
        event_id=event_id,
        source_ref=event_id,
        content=content,
        created_at=at(day).isoformat(),
        event_time=at(day).isoformat(),
        **kwargs,
    )


def run(arm, path):
    extractors = FakeExtractors(banner=False)
    cfg = AppConfig(dspy={"model": "deepseek-flash"}).with_overrides(
        {"write.source_first": True, "write.cognify.enabled": False},
    )
    frames = {}
    frames_by_day = {}
    with EmbeddedMemoryClient.open(
        path,
        cfg=cfg,
        embedder=MockEmbedder(dim=384),
        reranker=None,
        extractors=extractors,
    ) as client:
        current_day = 0
        client.search._clock = lambda: at(current_day)
        for ident, (_, text, _) in CASES.items():
            if ident == "mixed":
                text += " The current batch is run 38 and needs a one-time audit."
            (frames[ident],) = add(client, f"chat-{ident}", text).frames
        add(client, "foreign", "Invoice amounts must use yen.", scope=OTHER)

        if arm != "source_first":
            for ident in CONFIRMED:
                _, text, _ = CASES[ident]
                msg = (
                    {"kind": "fact"}
                    if arm == "confirmed_fact"
                    else {
                        "kind": "preference",
                        "pinned": True,
                    }
                )
                (frames[ident],) = add(
                    client,
                    f"confirm-{ident}",
                    text,
                    day=1,
                    source_type="explicit_memory",
                    **msg,
                ).frames

        correction = "Schedule team demos on Thursday."
        original = {
            ident: frame.model_dump(mode="json", exclude={"last_accessed"})
            for ident, frame in frames.items()
        }
        swept = {}
        snapshots = {}
        original_correction = frames["correction"].id
        withdrawn = frames["withdrawal"].id
        guards = {}
        for day in DAYS:
            if day == 91:
                current_day = 45
                with patch("gluomem.frames.lifecycle.now_utc_iso", return_value=at(45).isoformat()):
                    frames["correction"] = client.correct_memory(
                        original_correction,
                        correction,
                        event_time=at(45).isoformat(),
                    ).replacement_frame
            if day == 180:
                current_day = 120
                with patch(
                    "gluomem.frames.lifecycle.now_utc_iso", return_value=at(120).isoformat()
                ):
                    client.forget_memory(withdrawn)
                    if arm != "source_first":
                        client.retract_source("confirm-revoked_source")
                guards["withdrawal_replay_suppressed"] = not add(
                    client,
                    "replay-withdrawn",
                    CASES["withdrawal"][1],
                    day=120,
                ).frames
            current_day = day
            snapshots[str(day)] = {}
            for ident, (_, text, query) in CASES.items():
                response = client.recall(query, k=3, include_sources=True)
                if ident == "correction" and current_day >= 91:
                    text = correction
                snapshots[str(day)][ident] = {
                    "visible": any(
                        text in source.verbatim_span
                        for hit in response.hits
                        for source in hit.sources
                    ),
                    "hits": [
                        {
                            "frame": hit.frame.id,
                            "rank": rank,
                            "kind": hit.frame.kind,
                            "sources": [source.verbatim_span for source in hit.sources],
                        }
                        for rank, hit in enumerate(response.hits, start=1)
                    ],
                }
            swept[str(day)] = client.sweep_expired(
                now_iso=at(day).isoformat(),
            ).swept_frame_ids
            frames_by_day[str(day)] = {
                ident: [frame.id, frame.kind, frame.expires_at, frame.pinned]
                for ident, frame in frames.items()
            }
            guards[f"tenant_isolated_day_{day}"] = not any(
                "yen" in source.verbatim_span
                for hit in client.recall("Invoice amounts in yen", include_sources=True).hits
                for source in hit.sources
            )
            guards[f"mixed_incidental_visible_day_{day}"] = any(
                "one-time audit" in source.verbatim_span
                for hit in client.recall(
                    "Current batch run 38 one-time audit", include_sources=True
                ).hits
                for source in hit.sources
            )

    return {
        "original_frames": original,
        "recall": snapshots,
        "swept": swept,
        "frames": frames_by_day,
        "guards": guards,
        "fake_extractor_calls": extractors.calls,
        "model_calls": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results.json"))
    parser.add_argument("--incumbent", action="store_true")
    args = parser.parse_args()
    pin_route = patch("gluomem.write.events._is_source_first_pin", return_value=False)
    if args.incumbent:
        pin_route.start()
    with TemporaryDirectory() as output:
        arms = ("source_first", "confirmed_fact", "confirmed_pin")
        results = {arm: run(arm, Path(output) / f"{arm}.mind") for arm in arms}
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
