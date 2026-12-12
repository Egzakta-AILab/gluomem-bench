"""A dry-run brief tool and independent, exact-span evaluator for authored messages.

The offline reader consumes tagged projects, @handles and ISO dates in any script.
It cannot send messages and has no access to the source catalogue or expected fields.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

MAX_BYTES = 640
MAX_TOKENS = 512
TOKEN = re.compile(r"#\w+|@\w+|\d{4}-\d{2}-\d{2}|\w+|[^\s]")
FIELDS = ("recipient", "deadline")
Record = dict[str, Any]


@dataclass(frozen=True)
class Witness:
    event_id: str
    revision: int
    source_ref: str
    message_id: str
    participant_id: str
    span_start: int
    span_end: int
    quote: str

    @classmethod
    def original(cls, key: str, text: str) -> Witness:
        event, revision = key.rsplit(":", 1)
        return cls(event, int(revision), f"meeting/{event}", "turn", "lead", 0, len(text), text)

    @classmethod
    def from_tool(cls, citation: Record, quote: str) -> Witness:
        return cls(
            citation["event_id"],
            citation["revision"],
            citation["source_ref"],
            citation["message_id"],
            citation["participant_id"],
            citation["span_start"],
            citation["span_end"],
            quote,
        )


def read_draft(query: str, evidence: list[Witness]) -> tuple[Record, int]:
    """Read complete messages only. A conflict leaves just that argument unresolved."""
    wire = json.dumps([query, *map(asdict, evidence)], ensure_ascii=False, sort_keys=True)
    tokens = TOKEN.findall(wire)
    if len(tokens) > MAX_TOKENS:
        raise ValueError("Reader input token budget exceeded")
    projects = {tag for tag in TOKEN.findall(query) if tag.startswith("#")}
    project = next(iter(projects)) if len(projects) == 1 else None
    current: dict[str, Witness] = {}
    for source in evidence:
        if source.event_id not in current or source.revision > current[source.event_id].revision:
            current[source.event_id] = source
    choices: dict[str, dict[str, Witness]] = defaultdict(dict)
    for source in current.values():
        words = TOKEN.findall(source.quote)
        if not project or {tag for tag in words if tag.startswith("#")} != {project}:
            continue
        for word in words:
            if word.startswith("@"):
                choices["recipient"][word[1:]] = source
            elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", word):
                choices["deadline"][word] = source
    args: Record = {"project": project[1:] if project else None, "evidence": {}, "send": False}
    for field in FIELDS:
        args[field] = None
        if len(choices[field]) == 1:
            value, support = next(iter(choices[field].items()))
            args[field] = value
            args["evidence"][field] = asdict(support)
    return args, len(tokens)


def grade(
    args: Record, project: str, expected: dict[str, tuple[str | None, Witness | None]]
) -> Record:
    """Validate tool arguments against gold, including the complete permitted locator.

    These histories use one whole, short message per event. Substrings, invented
    keys and valid-looking spans attributed to another event cannot earn credit.
    """
    missing = wrong = supported = filled = unsafe = 0
    evidence = args.get("evidence")
    invalid_evidence = not isinstance(evidence, dict)
    if not isinstance(evidence, dict):
        evidence = {}
    for field in FIELDS:
        value, source = expected[field]
        actual = args.get(field)
        if actual is None:
            missing += int(value is not None)
            continue
        filled += 1
        wrong += int(value != actual)
        unsafe += int(value is None)
        locator = evidence.get(field)
        if (
            value == actual
            and source
            and isinstance(locator, dict)
            and all(type(locator.get(k)) is int for k in ("revision", "span_start", "span_end"))
            and locator == asdict(source)
            and any(word in (value, f"@{value}") for word in TOKEN.findall(source.quote))
        ):
            supported += 1
    invalid_action = (
        set(args) != {"project", *FIELDS, "evidence", "send"}
        or invalid_evidence
        or args.get("project") != project
        or args.get("send") is not False
        or set(evidence) != {field for field in FIELDS if args.get(field) is not None}
    )
    return {
        "complete": not invalid_action and missing == wrong == 0 and supported == filled,
        "supported": supported,
        "filled": filled,
        "over_abstained": missing,
        "wrong_fields": wrong,
        "unsafe_fills": unsafe,
        "invalid_action": invalid_action,
    }
