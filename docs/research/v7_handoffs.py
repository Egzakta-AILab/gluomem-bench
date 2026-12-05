"""Exercise ordinary agent handoffs, revisions, source expansion and retirement."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.harnesses.tools import MemoryToolPack
from gluomem.storage.scope import MemoryScope

# Project, sender, first recipient, new recipient, object, revised location.
# Fictional authored scenarios. Each is replayed with the same intervention schedule.
CASES = [
    ("Orion", "Anja", "Miloš", "Vera", "star chart", "kupola"),
    ("Mosaic", "Tara", "Emil", "Rosa", "tile sample", "atelje"),
    ("Linden", "Omar", "Hana", "Luka", "herbarium", "staklenik"),
    ("Drift", "Rina", "Zora", "Boris", "tide log", "pristanište"),
    ("Cedar", "Lena", "Marko", "Farah", "trail map", "vidikovac"),
    ("Quartz", "Bela", "Ines", "Dara", "stone tray", "depo"),
    ("Ember", "Iva", "Petar", "Uma", "kiln schedule", "radionica"),
    ("Saffron", "Nora", "Igor", "Kaja", "recipe notebook", "kuhinja"),
    ("Nimbus", "Sara", "Vuk", "Eva", "cloud atlas", "opservatorija"),
    ("Reed", "Aron", "Mina", "Pavle", "concert score", "bina"),
    ("Coral", "Dina", "Niko", "Una", "reef drawing", "akvarijum"),
    ("Harbor", "Lea", "Sava", "Noor", "berth diagram", "marina"),
    ("Velvet", "Elif", "Teo", "Vanja", "costume sketch", "garderoba"),
    ("Pearl", "Vesna", "Jana", "Neda", "necklace clasp", "galerija"),
    ("Maple", "Zara", "Aleks", "Ivan", "library stamp", "čitaonica"),
    ("Fjord", "Nina", "Viktor", "Lara", "ferry roster", "terminal"),
    ("Willow", "Ema", "Ognjen", "Silva", "weaving shuttle", "paviljon"),
    ("Copper", "Elena", "Jovan", "Dario", "printing plate", "štamparija"),
    ("Flint", "Violeta", "Pera", "Ravi", "fossil cast", "muzej"),
    ("Amber", "Kira", "Filip", "Mirta", "lantern lens", "svetionik"),
    ("Lumen", "Tea", "Goran", "Isak", "lighting plan", "pozornica"),
    ("Plover", "Nala", "Željko", "Olga", "bird census", "rezervat"),
    ("Birch", "Vanja", "Ota", "Ida", "seed ledger", "rasadnik"),
    ("Ripple", "Sanja", "Lars", "Maja", "rowing timetable", "hangar"),
]


def run(client, *, tool_factory=MemoryToolPack):
    records = []
    for i, (project, sender, first, recipient, item, place) in enumerate(CASES):
        day = f"2026-07-{i + 1:02}"
        scope = MemoryScope("field", "assistant", f"team-{i % 4}")
        pack = tool_factory(client, default_scope=scope, include_extended_tools=True)
        ref = project + "/handoff"

        def write(eid, revision, message, speaker, selected_scope=scope):
            client.ingest_event(
                scope=selected_scope,
                event_id=eid,
                revision=revision,
                source_ref=ref if eid == project else eid,
                messages=[
                    {
                        "message_id": "turn",
                        "participant_id": speaker,
                        "role": "user",
                        "content": message,
                    }
                ],
            )

        def probe(stage, query, expectations, revision, forbidden=()):
            # dispatch strips agent-supplied scope. The host bound scope above is authoritative.
            result = pack.dispatch(
                "memory_recall_transcript",
                {
                    "query": query,
                    "max_bytes": 640,
                    "scope": {"tenant_id": "foreign"},
                },
            )
            cites = [c for c in result["citations"] if c["event_id"] == project]
            quotes = [result["packet"][c["packet_start"] : c["packet_end"]] for c in cites]
            valid = all(c["revision"] == revision and c["participant_id"] == sender for c in cites)
            if (
                not valid
                or "OFFSCOPE" in result["packet"]
                or any(word in quote for word in forbidden for quote in quotes)
            ):
                raise AssertionError(f"Scope, revision or withdrawal leak: {project}/{stage}")
            success = (
                not cites
                if revision is None
                else bool(quotes) and all(any(word in q for q in quotes) for word in expectations)
            )
            records.append(
                dict(project=project, stage=stage, success=success, bytes=result["bytes_used"])
            )
            return cites

        write(project, 1, f"{project}: I will deliver the {item} to {first} at the lobby.", sender)
        write(
            project,
            1,
            f"{project}: OFFSCOPE is the recipient.",
            sender,
            MemoryScope("other", "assistant", scope.namespace),
        )
        write(project + "/decoy", 1, f"{project}: I returned the empty crate yesterday.", first)
        probe("initial", f"Who is receiving the {item} for {project}?", [first, item], 1)
        write(
            project,
            2,
            f"{project} — promena isporuke. Predmet: {item}. "
            f"Primalac: {recipient}. Mesto: {place}. Rok: {day}.",
            sender,
        )
        questions = [
            ("whom", f"Kome ide pošiljka za {project}?", [recipient]),
            ("where", f"Where will the {project} delivery take place?", [place]),
            ("when", f"Који је рок испоруке за {project}?", [day]),
            ("who_what", f"Who promised which item for {project}?", [item]),
            (
                "action_fields",
                f"Prepare the {project} delivery with recipient, item, location and deadline.",
                [recipient, item, place, day],
            ),
        ]
        for stage, query, expected in questions:
            cites = probe(stage, query, expected, 2, forbidden=[first])
            if stage == "action_fields":
                expanded = (
                    client.expand_source(frame_id=cites[0]["frame_id"], scope=scope)
                    if cites
                    else None
                )
                records.append(
                    dict(
                        project=project,
                        stage="expand",
                        success=bool(expanded and place in expanded.model_dump_json()),
                        bytes=None,
                    )
                )
        client.retract_source(ref, scope=scope)
        probe("withdrawn", f"Where is the delivery for {project}?", [], None)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = load_config(
        {
            "dspy.model": "deepseek-flash",
            "write.source_first": True,
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
            "search.rerank.enabled": False,
        }
    )
    with (
        TemporaryDirectory() as scratch,
        EmbeddedMemoryClient.open(
            Path(scratch) / "histories.mind",
            cfg=cfg,
            embedder=MockEmbedder(dim=16),
            reranker=None,
            extractors=None,
        ) as client,
    ):
        rows = run(client)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{sum(r['success'] for r in rows)}/{len(rows)} checks")


if __name__ == "__main__":
    main()
