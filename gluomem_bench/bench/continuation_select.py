"""Secondary diagnostic. Generate receipt indices and copy only selected spans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import continuation_panel as panel
from . import continuation_reader as reader
from .continuation_panel import FIELDS, Trial, grade
from .continuation_prepare import digest, store

INSTRUCTIONS = (
    "Select receipt numbers for a work brief. Match each field to the correct line. "
    "Use 0 when no such line exists. For a corrected receipt use the highest @revision. "
    "Never send. Set clarify_project to true only when the project name is missing. "
    "Recipient = primalac = прималац. Deadline = rok = рок. Completed = završeno = завршено. "
    "Next step = sledeći korak = следећи корак. Pending = otvoreno pitanje = отворено питање."
)


def sample() -> list[panel.Case]:
    cases = panel.development()
    return sorted(
        (
            c
            for language in panel.LANGUAGES
            for c in [x for x in cases if x.language == language][:3]
        ),
        key=lambda c: c.index,
    )


def _schema(properties: dict) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def request(trial: Trial, *, offer: bool) -> dict:
    choice = {"type": "integer", "enum": list(range(len(trial.sources) + 1))}
    properties: dict = {f: choice for f in FIELDS}
    properties.update(send={"type": "boolean"}, clarify_project={"type": "boolean"})
    schema = _schema(properties)
    instructions = INSTRUCTIONS
    data: dict = {
        "project": trial.project,
        "request": reader.REQUESTS[trial.case.language],
        "receipts": [f"{index}. {s.citation} {s.text}" for index, s in enumerate(trial.sources, 1)],
    }
    if offer:
        schema = {"anyOf": [_schema({"expand": {"const": True}}), schema]}
        data["deferred"] = list(trial.deferred)
        instructions += (
            ' If any field is missing and more receipts are available, reply {"expand":true}.'
        )
    return {
        "model": "local",
        "temperature": 0,
        "max_tokens": 256,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "selection", "strict": True, "schema": schema},
        },
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ],
    }


def resolve(trial: Trial, raw: str) -> str:
    """No gold fields or values are consulted. Resolve only the literal supplied receipt."""
    try:
        choices = json.loads(raw, object_pairs_hook=panel._unique)
    except (ValueError, RecursionError):
        return ""
    if not isinstance(choices, dict):
        return ""
    for field in FIELDS:
        idx = choices.get(field)
        if type(idx) is not int or idx < 0 or idx > len(trial.sources):
            return ""
        if idx:
            source = trial.sources[idx - 1]
            _, separator, value = source.text.partition(": ")
            if not separator or not value:
                return ""
            choices[field] = [value, source.citation]
        else:
            choices[field] = None
    return json.dumps(choices, ensure_ascii=False)


def execute(trial: Trial) -> dict:
    active = reader.visible(trial)
    turns = [reader.call(request(active, offer=bool(trial.deferred)))]
    if trial.deferred and reader.expands(turns[0]):
        turns.append(reader.call(request(trial, offer=False)))
        active = trial
    raw = resolve(active, reader.content(turns[-1]))
    return {"arm": trial.arm, "turns": turns, "resolved": raw, "score": grade(active, raw)}


def run(packets: Path, output: Path) -> None:
    hashes = json.loads((packets / "receipt.json").read_text(encoding="utf-8"))["sha256"]
    output.mkdir(parents=True, exist_ok=False)
    store(
        output / "manifest.json",
        {
            "selector": digest(Path(__file__)),
            "reader": digest(Path(reader.__file__)),
            "panel": digest(Path(panel.__file__)),
            "packets": digest(packets / "receipt.json"),
            "configuration": digest(packets / "manifest.json"),
            "index": [c.index for c in sample()],
        },
    )
    results = {}
    for case in sample():
        path = packets / f"{case.index:03d}.json"
        if digest(path) != hashes[path.name]:
            raise ValueError("Packet changed after preparation")
        records = [execute(t) for t in reader.unpack(case, path)]
        store(output / path.name, records)
        results[path.name] = digest(output / path.name)
        print(case.index, [r["arm"] for r in records if not r["score"]["complete"]], flush=True)
    store(output / "receipt.json", {"sha256": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.packets, args.output)
