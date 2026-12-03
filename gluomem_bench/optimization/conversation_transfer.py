"""Replay a local turn-window index over the frozen native write stream."""

import argparse
import hashlib
import json
import re
from calendar import month_name
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import median
from time import perf_counter

from .multitask_search import _BM25, _terms

BENCH = Path(__file__).resolve().parents[2]
PUBLIC = BENCH / "autoresearch/unified-261203/public"
OUT = BENCH / "autoresearch/transfer-261203/conversation"
BUDGET = 4096
MAX_UNIT = 1000
ARMS = {"expanded": True, "unexpanded": False}
TURN = re.compile(r"^\[(\d{4}-\d{2}-\d{2})\]\s+([^:\n]{1,40}):")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
MONTHS = {name.casefold(): i for i, name in enumerate(month_name) if i}
MONTH_DATE = re.compile(rf"\b({'|'.join(MONTHS)})\s+(\d{{1,2}})(?:st|nd|rd|th)?[,]?\s+(\d{{4}})\b")
TEMPORAL = frozenset(
    "after before during when date day month year first last next previous earlier later since".split()
)
STOP = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i in is "
    "it its me my of on or s she t that the their them they this to us was we were what when "
    "where which who will with would you your".split()
)


@dataclass(frozen=True)
class Unit:
    text: str
    speaker: str = ""
    day: str = ""
    turn: int = -1

    @property
    def size(self):
        return len(self.text.encode()) + 1


def bounded(text):
    """Keep long turns searchable at word boundaries, within a fixed byte bound."""
    while len(text.encode()) > MAX_UNIT:
        prefix = text.encode()[:MAX_UNIT].decode(errors="ignore")
        cut = max(prefix.rfind(" "), prefix.rfind("\n"))
        if cut < len(prefix) // 2:
            cut = len(prefix)
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


def units(source):
    """Rejoin page fragments, then use dated turns or plain lines as natural boundaries."""
    turn = []
    meta = None
    result = []

    def flush():
        if turn:
            day, speaker = meta
            ordinal = len(result)
            result.extend(
                Unit(text, speaker.casefold(), day, ordinal)
                for text in bounded("\n".join(turn).strip())
            )
            turn.clear()

    for line in source.split("\n"):
        match = TURN.match(line)
        if match:
            flush()
            meta = match.groups()
            turn.append(line)
        elif meta:
            turn.append(line)
        elif line.strip():
            result.extend(Unit(text) for text in bounded(line.strip()))
    flush()
    return tuple(result)


def date_mentions(query):
    dates = set(DATE.findall(query))
    for month, day, year in MONTH_DATE.findall(query):
        try:
            dates.add(date(int(year), MONTHS[month], int(day)).isoformat())
        except ValueError:
            continue
    return dates


class TurnIndex:
    def __init__(self, source):
        self.units = units(source)
        self.ranker = _BM25([Counter(_terms(u.text)) for u in self.units])
        self.speakers = {u.speaker for u in self.units if u.speaker}
        self.days = defaultdict(list)
        for index, unit in enumerate(self.units):
            if unit.day:
                self.days[unit.day].append(index)

    def packet(self, query, *, expand, max_bytes=BUDGET):
        query = query.casefold()
        words = set(_terms(query))
        terms = tuple(sorted(words - STOP or words))
        ranking = dict(self.ranker.rank(terms))
        priority = dict(ranking)
        if expand:
            self.expand(query, words, ranking, priority)

        chosen = []
        room = max_bytes + 1  # Unit sizes each include a separator, except the final unit.
        for index in sorted(priority, key=lambda i: (-priority[i], i)):
            size = self.units[index].size
            if size <= room:
                chosen.append(index)
                room -= size
        return "\n".join(self.units[i].text for i in sorted(chosen))

    def expand(self, query, words, ranking, priority):
        dates = date_mentions(query)
        speakers = {
            speaker
            for speaker in self.speakers
            if tuple(_terms(speaker)) and re.search(rf"(?<!\w){re.escape(speaker)}(?!\w)", query)
        }
        temporal = bool(words & TEMPORAL or dates)
        for index, score in ranking.items():
            unit = self.units[index]
            priority[index] = score * (
                1 + 0.20 * (unit.speaker in speakers) + 0.55 * (unit.day in dates)
            )
        for day in dates:
            for index in self.days[day]:
                priority[index] = max(priority.get(index, 0), 0.5)

        anchors = sorted(priority.items(), key=lambda item: (-item[1], item[0]))[:8]
        for index, anchor_score in anchors:
            unit = self.units[index]
            if not unit.day:
                continue
            radius = 2 if temporal else 1
            for other in range(max(0, index - radius), min(len(self.units), index + radius + 1)):
                if other == index:
                    continue
                neighbor = self.units[other]
                if neighbor.day != unit.day:
                    continue
                weight = 0.34
                if neighbor.turn == unit.turn or neighbor.speaker in speakers:
                    weight += 0.20
                if temporal or unit.speaker != neighbor.speaker:
                    weight += 0.12
                score = anchor_score * weight / abs(index - other)
                priority[other] = max(priority.get(other, 0), score)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def generate():
    corpus = read_json(PUBLIC / "inputs/holdout.json")
    original = read_json(PUBLIC / "freeze.json")
    expected = set(original["cases"])
    freeze = {
        "corpus_hash": digest(corpus),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "ranker_sha256": hashlib.sha256(
            Path(__file__).with_name("multitask_search.py").read_bytes()
        ).hexdigest(),
        "arms": ARMS,
        "byte_budget": BUDGET,
        "case_count": len(expected),
    }
    if freeze["corpus_hash"] != original["corpus_hash"]:
        raise ValueError("Native source stream differs from its freeze")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "freeze.json"
    if manifest.exists() and read_json(manifest) != freeze:
        raise ValueError("Frozen conversation experiment changed")
    write_json(manifest, freeze)

    packets = {arm: [] for arm in ARMS}
    builds = []
    for history in corpus["histories"]:
        pages = []
        index = None
        for step in history["steps"]:
            if step["op"] == "write":
                pages.append(step["text"])
                index = None
                continue
            if step["op"] != "ask":
                raise ValueError("Unexpected operation in the native source stream")
            if index is None:
                start = perf_counter()
                index = TurnIndex("".join(pages))
                builds.append(
                    {
                        "history": history["id"],
                        "units": len(index.units),
                        "latency_ms": (perf_counter() - start) * 1000,
                    }
                )
            for arm, expand in ARMS.items():
                start = perf_counter()
                text = index.packet(step["query"], expand=expand)
                elapsed = (perf_counter() - start) * 1000
                packets[arm].append(
                    {
                        "id": step["id"],
                        "text": text,
                        "status": "ok",
                        "latency_ms": elapsed,
                    }
                )
    for arm, rows in packets.items():
        if len(rows) != len(expected) or {row["id"] for row in rows} != expected:
            raise ValueError("Packets do not cover the frozen roster")
        if any(len(row["text"].encode()) > BUDGET for row in rows):
            raise ValueError("Conversation packet exceeds the byte budget")
        path = OUT / arm / "packets.jsonl"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            if any(
                left["text"] != right["text"]
                for left, right in zip(read_packets(path).values(), rows, strict=True)
            ):
                raise ValueError("Frozen packet contents changed")
            continue
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    if not (OUT / "builds.json").exists():
        write_json(OUT / "builds.json", builds)


def read_packets(path):
    return {
        row["id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
    }


def diagnose():
    """Inspect support only after both policy packet files have been materialized."""
    freeze = read_json(OUT / "freeze.json")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != freeze["source_sha256"]:
        raise ValueError("Serving and diagnostics must use the frozen source")
    arms = {arm: read_packets(OUT / arm / "packets.jsonl") for arm in ARMS}
    arms["native"] = read_packets(PUBLIC / "gluo/packets.jsonl")
    annotations = read_json(PUBLIC / "inputs/annotated-evidence.json")
    support = {
        ident: [_terms(u.text) for u in units(row["text"])]
        for ident, row in annotations.items()
        if row["status"] == "ok" and row["all_support_ingested"]
    }
    summary = {}
    per_case = defaultdict(dict)
    for arm, packets in arms.items():
        hits, totals = 0, 0
        for ident, packet in packets.items():
            row = {"bytes": len(packet["text"].encode()), "latency_ms": packet["latency_ms"]}
            if ident in support:
                evidence = " " + " ".join(_terms(packet["text"])) + " "
                count = sum(" " + " ".join(turn) + " " in evidence for turn in support[ident])
                row.update(support_matches=count, support_units=len(support[ident]))
                hits += count
                totals += len(support[ident])
            per_case[ident][arm] = row
        summary[arm] = {
            "packets": len(packets),
            "median_bytes": median(len(p["text"].encode()) for p in packets.values()),
            "median_retrieval_ms": median(p["latency_ms"] for p in packets.values()),
            "all_support_cases": sum(
                r[arm].get("support_matches", -1) == r[arm].get("support_units")
                for r in per_case.values()
            ),
            "support_matches": hits,
            "support_units": totals,
        }
    write_json(OUT / "diagnostics.json", {"summary": summary, "by_case": per_case})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "diagnose"))
    {"generate": generate, "diagnose": diagnose}[parser.parse_args().stage]()
