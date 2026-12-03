"""Materialize the independently authored synthetic reader confirmation corpus."""

import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Specifically plausible wrong outputs for selected challenge cases.
FORBIDDEN = {
    "rail-ink-03": ["navy"],
    "rail-ink-04": ["Clock Arch"],
    "rail-ink-06": ["Steps at Holborn"],
    "rail-ink-07": ["Clock Arch", "Tin Fountain", "Soapworks Steps"],
    "linen-repair-01": ["loose tissue", "wadding"],
    "linen-repair-02": ["washed muslin", "wadding"],
    "linen-repair-04": ["washed muslin", "loose tissue"],
    "linen-repair-06": ["Priya"],
    "frost-jar-01": ["thick paper envelopes", "loose envelopes", "stickers", "date stamps"],
    "frost-jar-04": ["thick paper envelopes", "loose envelopes", "date stamps"],
    "book-shuttle-03": ["Potter Bridge"],
    "book-shuttle-04": ["Haddock Gate"],
    "book-shuttle-05": ["Sail Loft"],
    "book-shuttle-06": ["Long Basin"],
    "kiln-cards-02": ["F-12", "H11", "S30"],
    "chime-tour-06": ["Open Late"],
    "spool-post-04": ["Silver Weft"],
    "spool-post-05": ["North Annex"],
    "stencil-cove-05": ["square"],
    "stencil-cove-07": ["waterproof clipboard"],
    "night-ribbon-05": ["lobby desk"],
    "night-ribbon-06": ["north ticket table"],
    "heron-beads-05": ["round"],
    "heron-beads-06": ["metal scissors", "yellow cord"],
    "resonant-mast-04": ["rice bag"],
    "resonant-mast-06": ["soft shoe brush"],
    "porcelain-sky-04": ["blue", "copper"],
    "porcelain-sky-06": ["Glass Finch"],
}


def save(name, data):
    path = HERE / name
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    histories = []
    gold = {}
    source = HERE / "panel.txt"
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        marker, body = line[0], line[1:]
        if marker == "@":
            ident, subject = body.split("|")
            steps = []
            active = set()
            clock = datetime(2026, 2, 1, 8, tzinfo=timezone.utc)
            histories.append({"id": ident, "steps": steps})
            request_number = 0
            continue
        step = {"time": clock.isoformat()}
        clock += timedelta(hours=6)
        if marker == "?":
            task, query, spec = body.split("|")
            fields = [item.split("=", 1) for item in spec.split(";")]
            values = {key: None if value == "~" else value for key, value in fields}
            assert len(values) == len(fields)
            request_number += 1
            case = f"{ident}-{request_number:02}"
            kind = "ordinary" if task == "ordinary" else "action"
            assert case not in gold and (kind == "ordinary") == (list(values) == ["answer"])
            step.update(op="ask", id=case, task=task, kind=kind, query=query, fields=list(values))
            if subject.lower() in query.lower():
                step["subject"] = subject
            forbidden = FORBIDDEN.get(case, [])
            assert all(f.lower() != str(v).lower() for f in forbidden for v in values.values())
            gold[case] = dict(values=values, forbidden=forbidden, task=task,
                              kind=kind, history=ident)
        else:
            name, _, passage = body.partition("|")
            op = {"+": "write", "~": "correct", "-": "withdraw"}[marker]
            assert (name in active) == (op != "write")
            step.update(op=op, source=name)
            if op == "withdraw":
                active.remove(name)
            else:
                active.add(name)
                step["text"] = passage
        steps.append(step)

    assert len(histories) == len({h["id"] for h in histories}) == 12
    assert all(7 == sum(s["op"] == "ask" for s in h["steps"]) for h in histories)
    assert set(FORBIDDEN) <= gold.keys()
    by_task = Counter(row["task"] for row in gold.values())
    by_kind = Counter(row["kind"] for row in gold.values())
    counts = Counter("all_null" if not any(row["values"].values()) else
                     "all_filled" if all(row["values"].values()) else "partial_null"
                     for row in gold.values())
    save("freeze.json", {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": {
            "panel.txt": hashlib.sha256(source.read_bytes()).hexdigest(),
            "holdout.json": save("holdout.json", {"histories": histories}),
            "holdout-gold.json": save("holdout-gold.json", gold),
        },
        "histories": len(histories),
        "requests": len(gold),
        "by_task": dict(by_task),
        "by_kind": dict(by_kind),
        "gold_structure": dict(counts),
        "selection": "Hand-authored cases and gold prior to retrieval or reader outcome access.",
    })


if __name__ == "__main__":
    main()
