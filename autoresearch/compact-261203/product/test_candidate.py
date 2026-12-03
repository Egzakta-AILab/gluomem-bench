"""Scope, lifecycle and byte-cap checks for the isolated compact candidate."""

import pytest
from candidate import recall_compact
from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.storage.scope import MemoryScope


def test_candidate_uses_only_verbatim_active_facets(tmp_path):
    cfg = load_config(
        {
            "dspy.model": "deepseek-flash",
            "write.source_first": True,
            "write.cognify.enabled": False,
        }
    )
    scope = MemoryScope("team", "sam", "compact-research")
    source = (
        "[2025-01-01] Ada: The night crew checked the tram. "
        "Its access token is żółw. A second shift starts in June."
    )
    with EmbeddedMemoryClient.open(
        tmp_path / "research.mind",
        cfg=cfg,
        embedder=MockEmbedder(),
        extractors=None,
        reranker=None,
    ) as client:

        def write(ident, text):
            return client.ingest_event(
                scope=scope,
                event_id=ident,
                revision=1,
                source_ref=ident,
                source_type="chat_turn",
                messages=[{"message_id": ident, "role": "user", "content": text}],
            )

        event = write("admitted", source)
        write("foreign-to-admission", "The tram's extra access token is secret.")
        ids = [event.source_event_row_id]
        for native in (False, True):
            compact = recall_compact(
                client,
                "access token żółw",
                scope=scope,
                source_event_row_ids=ids,
                include_native=native,
                max_bytes=85,
            )
            assert "Its access token is żółw." in compact
            assert len(compact.encode()) <= 85
            assert all(line in source for line in compact.splitlines())
            assert "second shift" not in compact and "secret" not in compact
        with pytest.raises(ValueError, match="MemoryScope"):
            recall_compact(client, "token", scope=None, source_event_row_ids=ids)
        client.db.execute(
            "UPDATE memory_frames SET expires_at = '2000-01-01T00:00:00' WHERE id = ?",
            (event.frames[0].id,),
        )
        assert recall_compact(client, "token", scope=scope, source_event_row_ids=ids) == ""
