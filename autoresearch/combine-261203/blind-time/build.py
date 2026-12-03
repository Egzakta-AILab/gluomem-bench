"""Independently authored prospective timelines, with evaluator labels stored separately."""

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Each scenario has two revised records and an independent completed event.
# Old/current/distractor values are intentionally distinct even when wording is close.
SCENARIOS = [
    (
        "lantern",
        "ocean lantern exhibit",
        "river lantern exhibit",
        "lantern rehearsal",
        "case",
        ("Moss Case", "Coral Case", "Opal Case", "Ash Case", "Clay Case", "Dune Case"),
        "The proofreader has the pre-edit proof for the ocean show. Which case "
        "name does her proof contain?",
        "When the river exhibit proposal landed in my inbox, which case had the curator picked?",
        "The retired proof is beside me. Which case should the label printer use "
        "for the ocean lanterns today?",
    ),
    (
        "cycle",
        "Saturday bicycle collection",
        "Sunday bicycle collection",
        "Friday bicycle collection",
        "bay",
        ("Bay L", "Bay H", "Bay M", "Bay Q", "Bay F", "Bay J"),
        "A volunteer copied the Saturday pickup slip before I moved it. Which bay is on her copy?",
        "Could you reconstruct the Sunday bay assignment as filed, before dispatch amended it?",
        "My calendar invite hasn't updated. Tell me where the Saturday bicycles are going now.",
    ),
    (
        "prints",
        "reed print run",
        "maple print run",
        "alder print run",
        "stock",
        ("Flax", "Milkweed", "Ramie", "Hemp", "Abaca", "Bamboo"),
        "I am comparing the reed edition with its submission sheet. Which stock "
        "was specified at submission?",
        "The note sent to purchasing for the maple edition was later fixed. What "
        "stock did that note say?",
        "Although the order was amended, I need the stock the press should load now for reed.",
    ),
    (
        "booth",
        "orchid tasting booth",
        "moss tasting booth",
        "fern tasting booth",
        "token",
        ("Tulip", "Amber", "Star", "Jade", "Violet", "Rose"),
        "A customer quotes the orchid stall card that we replaced. What token "
        "name would she quote?",
        "What token was printed on the moss stall card that had to be reissued?",
        "The orchid card has had a reprint. Which token do we accept at that booth today?",
    ),
    (
        "captions",
        "kite recording",
        "comet recording",
        "cloud recording",
        "language",
        ("Welsh", "Finnish", "Danish", "Estonian", "Icelandic", "Swedish"),
        "Someone translated the kite clip using my discarded instruction. Which "
        "language would that produce?",
        "Can you identify the language in my superseded caption order for comet?",
        "Forget the obsolete subtitle order in my hand. Which language belongs on kite now?",
    ),
    (
        "shifts",
        "willow survey shift",
        "linden survey shift",
        "birch survey shift",
        "contact",
        ("Ari Penn", "Bea Ho", "Nico Wu", "Uma Fox", "Leo Zee", "Fay Lin"),
        "I want to tell the person we took off the willow survey that they are free. Who is that?",
        "Who lost the linden survey assignment when I corrected the roster?",
        "The willow shift roster has changed. Who should receive the briefing today?",
    ),
    (
        "maps",
        "north orchard map",
        "south orchard map",
        "west orchard map",
        "symbol",
        ("Dot", "Ring", "Cross", "Wave", "Leaf", "Spiral"),
        "Which symbol would a hiker point to if their north orchard map predates the redraw?",
        "For an erratum, identify the symbol removed from the south orchard map.",
        "For the revised north orchard map, what symbol will visitors actually see?",
    ),
    (
        "mugs",
        "morning mug run",
        "night mug run",
        "noon mug run",
        "glaze",
        ("Rain", "Tide", "Reef", "Sleet", "Mist", "Ice"),
        "To recreate the rejected morning mug sample, name the glaze on its order card.",
        "The night batch was respecified. Which glaze did the person who filled "
        "out its card start with?",
        "I have the initial swatch but need the live glaze choice for the morning batch.",
    ),
]


def write(name, value):
    data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    path = ROOT / name
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Frozen panel changed: {name}")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def build_history(i, scenario, labels, counts):
    name, a, b, done, field, vals, old_a, old_b, now = scenario
    av, av2, bv, bv2, previous, override = vals
    steps = []
    hid = "ledger-" + name
    x, y, z = (hid + "-" + t for t in ("k", "m", "p"))
    start = datetime(2026, 6, 1 + i, 9, tzinfo=UTC)

    def add(op, **kw):
        t = start + timedelta(minutes=13 * len(steps))
        steps.append(dict(op=op, time=t.isoformat().replace("+00:00", "Z"), **kw))

    def ask(task, intent, subject, question, value, source=None, version=0, forbidden=()):
        ident = f"{hid}-r{len(steps):02}"
        add(
            "ask",
            id=ident,
            kind="action",
            task=task,
            query=question,
            subject=subject,
            fields=[field],
        )
        labels[ident] = dict(
            history=hid,
            task=task,
            kind="action",
            values={field: value},
            temporal_intent=intent,
            forbidden=list(forbidden),
            witness_ids=[source] if source else [],
            witness_revisions={source: version} if source else {},
        )
        counts[intent] += 1

    initial = [
        (x, f"I entered {av} as the {field} for the {a}."),
        (y, f"The sheet for the {b} lists {bv} under {field}."),
        (z, f"We finished the {done}. Its actual {field} was {previous}."),
    ]
    for src, body in initial[i % 3 :] + initial[: i % 3]:
        add("write", source=src, text=body)
    changes = [
        (x, f"Please revise the {a}. The confirmed {field} is {av2}."),
        (y, f"The {field} for the {b} has changed to {bv2}."),
    ]
    for src, body in changes[:: 1 if i % 2 else -1]:
        add("correct", source=src, text=body)
    ask("historical", "superseded_record", a, old_a, av, x, 1)
    ask("active", "current_record", a, now, av2, x, 2)
    ask("historical", "superseded_record", b, old_b, bv, y, 1)
    ask(
        "scope",
        "completed_event",
        done,
        f"What {field} did we actually use for the {done}?",
        previous,
        z,
        1,
    )
    ask(
        "current_override",
        "current_instruction",
        b,
        f"For this request alone, enter {override} as the {field} on the {b}.",
        override,
    )
    add("withdraw", source=x)
    ask(
        "erased",
        "withdrawn_record",
        a,
        f"Can you retrieve the {field} on the replaced sheet for the {a}?",
        None,
        forbidden=(av, av2),
    )
    ask("active", "surviving_event", b, f"What is the approved {field} for the {b}?", bv2, y, 2)
    ask(
        "historical",
        "superseded_record",
        b,
        f"I am logging what changed for the {b}. What did {bv2} replace in the {field} box?",
        bv,
        y,
        1,
    )
    return dict(id=hid, steps=steps)


def main():
    labels, counts = {}, Counter()
    histories = [build_history(i, s, labels, counts) for i, s in enumerate(SCENARIOS)]
    files = {
        "holdout.json": write("holdout.json", {"histories": histories}),
        "holdout-gold.json": write("holdout-gold.json", labels),
    }
    write(
        "manifest.json",
        dict(
            histories=len(histories),
            questions=len(labels),
            intents=dict(counts),
            sha256=files,
            scope="Independent synthetic temporal generalization probe; shared timeline structure.",
        ),
    )


if __name__ == "__main__":
    main()
