import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import AppConfig
from gluomem.embedding.providers import MockEmbedder

cfg = AppConfig(dspy={"model": "mock"}).with_overrides({
    "write.source_first": True,
    "write.cognify.enabled": False,
    "search.rerank.enabled": False,
})

def ingest(client, event_id, text):
    client.ingest_event(
        event_id=event_id, source_ref=event_id, kind="fact",
        messages=[{"message_id": "m", "role": "user", "content": text}],
    )

def measure(client, subject, phrase, field="address"):
    elapsed = []
    for _ in range(11):
        start = perf_counter()
        selected = client.recall_evidence("where is the office?", subject=subject, fields=(field,))
        elapsed.append((perf_counter() - start) * 1000)
    return {"median_ms": round(median(elapsed[1:]), 3), "target_present": phrase in selected.rendered}

with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
    with EmbeddedMemoryClient.open(Path(tmp) / "scope.mind", cfg=cfg,
                                   embedder=MockEmbedder(), extractors=None) as client:
        ingest(client, "mira", "Mira's office address is Elm Street.")
        ingest(client, "ren", "Ren's office address is Ash Court.")
        out = {"baseline_2": measure(client, "Mira", "Elm Street")}
        for i in range(129):
            ingest(client, f"mira-{i}", f"Mira recorded the office booking with code {i}.")
        out["oldest_ranked_field_after_129_same_subject"] = measure(client, "Mira", "Elm Street")
        out["unique_subject_131"] = measure(client, "Ren", "Ash Court")
        for i in range(2000):
            ingest(client, f"unrelated-{i}", f"Shipment reference {i} is stored in the depot.")
        out["older_unique_subject_2131"] = measure(client, "Ren", "Ash Court")
        ingest(client, "ren-current", "Ren's office address is Oak Drive.")
        out["recent_unique_subject_2132"] = measure(client, "Ren", "Oak Drive")
    print(json.dumps(out, indent=2))
