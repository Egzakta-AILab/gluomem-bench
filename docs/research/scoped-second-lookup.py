"""Exercise bounded second-query source recall through the embedded SDK, offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import runpy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import AppConfig
from gluomem.context.working_memory import estimate_tokens
from gluomem.embedding.providers import MockEmbedder
from gluomem.search.sources import format_source_evidence

HARNESS = runpy.run_path(str(Path(__file__).with_name("scoped-product-recall.py")))
SCOPES = HARNESS["OTHER_SCOPES"]
SCOPE = HARNESS["PRIMARY"]
write = HARNESS["write"]
SEED_DEPTH, SECOND_DEPTH = 6, 2
WORD = re.compile(r"[a-z][a-z0-9-]{3,}")
MENTION = re.compile(r"\b(?:[A-Z]{2,}[0-9-]*|[A-Z][a-z]{2,}(?: [A-Z][a-z]{2,})*)\b")
STOP = set(
    (
        "about could does from have latest please recall that this what when where which with would"
    ).split()
)


@dataclass(frozen=True)
class Case:
    name: str
    category: str
    topic: str
    question: str
    turns: tuple[str, ...]
    link_index: int | None = None
    fact_index: int | None = None
    retract_index: int | None = None


CASES = (
    Case(
        "parcel",
        "linked entity",
        "ceramic parcel",
        "Which locker holds the ceramic parcel?",
        (
            "I checked the ceramic parcel intake record after lunch.",
            "The ceramic parcel is logged under the label Amber Finch.",
            "Please use locker 36 for the crate marked Amber Finch.",
            "Reception borrowed a hand cart to move some other packages.",
        ),
        1,
        2,
    ),
    Case(
        "festival",
        "linked entity",
        "shadow festival",
        "Who is the safety lead for the shadow festival?",
        (
            "Please keep the shadow festival permits in the office.",
            "The shadow festival safety paperwork went to team Cedar Loom.",
            "For team Cedar Loom, the site safety lead is Irina Petrescu.",
            "The rehearsal team will collect the lantern cables tomorrow.",
        ),
        1,
        2,
    ),
    Case(
        "delivery",
        "correction",
        "linen pickup",
        "What is the corrected linen pickup time?",
        (
            "The linen pickup estimate used to be 10:00.",
            "The linen pickup booking appears under route Silver Otter.",
            "For route Silver Otter, the confirmed pickup time is now 16:45.",
            "The driver signed the generic equipment clearance sheet.",
        ),
        1,
        2,
        0,
    ),
    Case(
        "tank",
        "correction",
        "water tank",
        "What is the corrected water tank capacity?",
        (
            "An old note gave the water tank capacity as 900 liters.",
            "The water tank specification filed with vendor Maple Drum is the latest.",
            "Per Maple Drum, the corrected operating capacity is 740 liters.",
            "The contractor returned the keys after the pressure test.",
        ),
        1,
        2,
        0,
    ),
    Case(
        "snack",
        "preference",
        "orienteering lunch",
        "What is Lena's preference for the orienteering lunch?",
        (
            "The orienteering lunch menu may use the usual advance order form.",
            "For the orienteering lunch use Lena's preference card under alias Copper Reed.",
            "On the card for Copper Reed the requested meal is chickpea stew.",
            "An extra outdoor table may be borrowed from the library.",
        ),
        1,
        2,
    ),
    Case(
        "lighting",
        "preference",
        "rehearsal lighting",
        "What does Niko prefer for rehearsal lighting?",
        (
            "The rehearsal lighting setup may need a second extension cord.",
            "Niko's rehearsal lighting preference is filed under Violet Arc.",
            "For Violet Arc, use warm white at 35 percent.",
            "Someone has set aside fresh batteries in the recording room.",
        ),
        1,
        2,
    ),
    Case(
        "ferry",
        "no link or withdrawn",
        "dawn ferry",
        "Which dock will the dawn ferry use?",
        (
            "The dawn ferry boarding dock has not been assigned.",
            "The dawn ferry volunteer window starts at 05:00.",
            "The afternoon harbor shuttle departs from dock 19.",
            "Staff verified the radio battery and stall clearance.",
        ),
    ),
    Case(
        "archive",
        "no link or withdrawn",
        "archive pass",
        "What is the door code for the archive pass?",
        (
            "The archive pass request is filed under case Flint Kite.",
            "The temporary door code for Flint Kite is 4826.",
            "The door code memo filed for the archive pass was withdrawn.",
            "Staff can request a fresh memo when the panel is restarted.",
        ),
        0,
        None,
        1,
    ),
)


def lookup(client, query, depth, scope=SCOPE):
    return client.recall(query, k=depth, include_sources=True, scope=scope, now_iso="2025-02-01")


def sources(response):
    return [(hit, source) for hit in response.hits for source in hit.sources]


def next_query(query, evidence):
    """Use first ranked source-linked names absent from the question."""
    normalized = query.lower()
    terms = set(WORD.findall(normalized)) - STOP
    names = {}
    for _, source in evidence:
        text = source.verbatim_span
        if not terms.intersection(WORD.findall(text.lower())):
            continue
        for match in MENTION.finditer(text):
            mention = match.group()
            if match.start() and mention.lower() not in normalized:
                names.setdefault(mention, None)
    return " ".join(list(names)[:2])


def measure(responses, case):
    evidence = {}
    payloads = [response.model_dump_json(exclude={"latency_ms"}) for response in responses]
    for response in responses:
        for hit, source in sources(response):
            evidence.setdefault(
                (source.event_id, source.revision, source.message_id, source.verbatim_span),
                format_source_evidence(source, event_time=hit.frame.event_time),
            )
    render = "\n".join(evidence.values())

    def covered(index):
        if index is None:
            return None
        return (f"turn-{index}", 1, "said", case.turns[index]) in evidence

    absent = (
        case.turns[case.retract_index] not in render if case.retract_index is not None else None
    )
    scope_clear = all(
        "private:record" not in payload and "PRIVATEGUARD" not in payload for payload in payloads
    )
    if not scope_clear or absent is False:
        raise AssertionError("Scope or evidence retraction guard failed")
    return {
        "fact_covered": covered(case.fact_index),
        "intermediate_covered": covered(case.link_index),
        "withdrawn_quote_absent": absent,
        "scope_isolated": scope_clear,
        "calls": len(responses),
        "sdk_bytes": sum(len(payload.encode()) for payload in payloads),
        "sdk_tokens_estimated": sum(estimate_tokens(payload) for payload in payloads),
        "source_bytes": len(render.encode()),
        "source_tokens_estimated": estimate_tokens(render),
        "sources": [key[0] for key in evidence],
    }


def run(path, case, *, routine_count=7):
    with EmbeddedMemoryClient.open(
        path,
        cfg=AppConfig(dspy={"model": "deepseek-flash"}),
        embedder=MockEmbedder(),
        extractors=None,
        reranker=None,
    ) as client:
        for index, text in enumerate(case.turns):
            write(client, f"turn-{index}", f"2025-01-{index + 1:02}", text)
        for index in range(routine_count):
            write(
                client,
                f"routine-{index}",
                f"2025-01-{index + 10:02}",
                f"The {case.topic} checklist item {index + 1} was reviewed at the daily briefing.",
            )
        if case.retract_index is not None:
            client.retract_source(f"turn-{case.retract_index}", scope=SCOPE)
        for scope in SCOPES:
            write(
                client,
                "private",
                "2025-01-08",
                f"The {case.topic} record mentions PRIVATEGUARD.",
                ref="private:record",
                scope=scope,
            )
            assert any(
                source.source_ref == "private:record"
                for _, source in sources(lookup(client, case.topic, 1, scope))
            )
        fixed = lookup(client, case.question, SEED_DEPTH + SECOND_DEPTH)
        seed = lookup(client, case.question, SEED_DEPTH)
        followup_query = next_query(case.question, sources(seed))
        followup = [lookup(client, followup_query, SECOND_DEPTH)] if followup_query else []
        return {
            "case": case.name,
            "category": case.category,
            "followup_query": followup_query,
            "fixed": measure([fixed], case),
            "seed": measure([seed], case),
            "lookup": measure([seed, *followup], case),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.output.resolve().parent) as tmp:
        rows = [run(Path(tmp) / f"{case.name}.mind", case) for case in CASES]
        plumbing_case = Case(
            "branch-control",
            "mechanical branch control",
            "woodshop pass",
            "Which room handles the woodshop pass?",
            (
                "The woodshop pass is tracked under alias Granite Wren.",
                "The alias Granite Wren is serviced in room 27.",
            ),
            0,
            1,
        )
        branch_control = run(Path(tmp) / "branch-control.mind", plumbing_case, routine_count=0)
        assert branch_control["lookup"]["calls"] == 2
    args.output.write_text(
        json.dumps(
            {
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "fixed_k": SEED_DEPTH + SECOND_DEPTH,
                "seed_k": SEED_DEPTH,
                "followup_k": SECOND_DEPTH,
                "measurements": rows,
                "branch_control": branch_control,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
