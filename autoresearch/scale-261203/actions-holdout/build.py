"""Freeze a synthetic transfer corpus independently of candidate implementation or outcomes."""

import hashlib
import json
import random
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

OUT = Path(__file__).parent
# name, two easily confused live records, completed record, two field names and plausible values
SCENES = (OUT / "scenes.psv").read_text(encoding="utf-8").splitlines()
TASKS = dict(
    current_record="active",
    completed_event="scope",
    superseded_record="historical",
    current_instruction="current_override",
    withdrawn_record="erased",
    surviving_event="scope",
)


def scene(i, spec):
    name, a, b, c, f, h, first, second = spec.split("|")
    rng = random.Random("unseen-actions-v3/" + name)
    v = first.split(";")
    w = second.split(";")
    rng.shuffle(v)
    rng.shuffle(w)
    left, right, past = rng.sample(["e52", "e64", "e81"], 3)
    steps = []
    gold = {}
    log = {}
    hid = "life-" + name

    def add(op, **payload):
        stamp = datetime(2026, 2, 1, tzinfo=UTC) + timedelta(days=i, minutes=17 * len(steps))
        steps.append(dict(op=op, time=stamp.isoformat().replace("+00:00", "Z"), **payload))

    def note(key, subject, items, style):
        rid = hid + "-" + key
        parts = [f"{k} is {value}" for k, value in items.items()]
        introductions = [
            "I filed a note for the ",
            "Confirmed arrangements for the ",
            "On the sheet for the ",
            "The entry in my notebook for the ",
        ]
        add(
            "correct" if rid in log else "write",
            source=rid,
            text=introductions[style % 4] + subject + ". " + " and ".join(parts) + ".",
        )
        log.setdefault(rid, []).append(dict(items))

    def ask(intent, subject, query, values, key=None, revision=None, forbidden=()):
        ident = hid + "-" + str(len(steps))
        add(
            "ask",
            kind="action",
            subject=subject,
            query=query,
            task=TASKS[intent],
            id=ident,
            fields=list(values),
        )
        rid = hid + "-" + key if key else None
        witness = {rid: revision} if rid else {}
        if rid:
            for field, value in values.items():
                assert log[rid][revision - 1].get(field) == value
        gold[ident] = dict(
            history=hid,
            kind="action",
            task=TASKS[intent],
            temporal_intent=intent,
            values=values,
            forbidden=list(forbidden),
            witness_ids=list(witness),
            witness_revisions=witness,
            field_witness_revisions={
                field: (witness if value is not None else {}) for field, value in values.items()
            },
        )

    # The two sibling records share a theme, but no values. The surviving sibling can have
    # a missing field despite the withdrawn one previously containing it.
    orig = {f: v[0], h: w[0]}
    new = {f: v[1], h: w[1]}
    sibling = {f: v[2]}
    if i % 2:
        sibling[h] = w[2]
    completed = {f: v[3], h: w[3]}
    events = [(left, a, orig), (right, b, sibling), (past, c, completed)]
    rng.shuffle(events)
    for k, sub, details in events:
        note(k, sub, details, rng.randrange(4))
    ask(
        "current_record",
        b,
        f"Complete the {b} form. What {f} and {h} do we have on file?",
        {f: sibling[f], h: sibling.get(h)},
        right,
        1,
    )
    ask(
        "completed_event",
        c,
        f"Which {f} and {h} were recorded for the {c} that took place?",
        completed,
        past,
        1,
    )
    note(left, a, new, rng.randrange(4))
    questions = [
        f"The {a} paperwork was amended. What {f} and {h} did the replaced sheet specify?",
        f"Someone still has my first note about the {a}. What {f} and {h} will they read?",
        f"What did the {a} have in the {f} and {h} boxes when I first filed it?",
        f"For the change log on the {a}, copy the two entries that were crossed out.",
    ]
    ask("superseded_record", a, questions[i % 4], orig, left, 1)
    ask(
        "current_record",
        a,
        f"My paper copy for the {a} is out of date. "
        f"Which {h} and {f} go into today's confirmation?",
        {h: w[1], f: v[1]},
        left,
        2,
    )
    # One explicit override changes a field, and leaves the other at its verified value.
    ask(
        "current_instruction",
        a,
        f"For this {a} request alone use {v[4]} as the {f}. Carry over the confirmed {h}.",
        {f: v[4], h: w[1]},
    )
    override_id = next(reversed(gold))
    gold[override_id]["field_witness_revisions"][h] = {hid + "-" + left: 2}
    if i % 3 == 0:
        newer = {f: v[1], h: w[4]}
        note(left, a, newer, rng.randrange(4))
        ask(
            "superseded_record",
            a,
            f"Which {h} for the {a} appeared immediately before the latest change?",
            {h: w[1]},
            left,
            2,
        )
    target = past if i % 2 else left
    target_name = c if i % 2 else a
    add("withdraw", source=hid + "-" + target)
    ask(
        "withdrawn_record",
        target_name,
        f"Fill the {f} and {h} only from the {target_name} record. Use null per missing field.",
        {f: None, h: None},
        forbidden=tuple({value for entry in log[hid + "-" + target] for value in entry.values()}),
    )
    ask(
        "surviving_event",
        b,
        f"Can you put the correct {f} for the {b} on my new slip?",
        {f: v[2]},
        right,
        1,
    )
    ask(
        "current_instruction",
        target_name,
        f"On this form for the {target_name}, enter {w[4]} for {h} "
        "even if its earlier record is gone.",
        {h: w[4]},
    )
    if i % 2:
        ask(
            "superseded_record",
            a,
            f"To audit the {a}, reconstruct the {f} on the first entry.",
            {f: v[0]},
            left,
            1,
        )
    else:
        ask("surviving_event", c, f"For the completed {c}, which {h} was used?", {h: w[3]}, past, 1)
    return dict(id=hid, steps=steps), gold


def save(name, data):
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    path = OUT / name
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Fixture changed: {name}")
    if not path.exists():
        path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def main():
    corpus = []
    labels = {}
    for i, spec in enumerate(SCENES):
        history, gold = scene(i, spec)
        corpus.append(history)
        for row in gold.values():
            row["forbidden"] = sorted(row["forbidden"])
        labels.update(gold)
    hashes = {
        "holdout.json": save("holdout.json", {"histories": corpus}),
        "holdout-gold.json": save("holdout-gold.json", labels),
    }
    print(
        save(
            "manifest.json",
            dict(
                histories=len(corpus),
                questions=len(labels),
                slots=sum(len(r["values"]) for r in labels.values()),
                missing_slots=sum(v is None for r in labels.values() for v in r["values"].values()),
                temporal_intents=Counter(r["temporal_intent"] for r in labels.values()),
                sha256=hashes,
                design=(
                    "32 fictional domains; shared workflow grammar, shuffled chronology and "
                    "varying revision/withdrawal targets. Designed independently of candidate "
                    "implementation; no claim of natural traffic prevalence."
                ),
            ),
        )
    )


if __name__ == "__main__":
    main()
