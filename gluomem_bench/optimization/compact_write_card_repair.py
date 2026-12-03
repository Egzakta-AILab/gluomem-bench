"""Repair malformed card writes without changing qualified initial cards or reading QA."""

import hashlib
import json
import time
from collections import Counter

from . import compact_write_cards as cards
from .chrono_reader import read_json, rows, sha
from .decision_reader import append

BASE = cards.OUT
OUT = BASE / "repair"
LIMIT = 6
MAX_PROPOSALS = 3
MAX_OUTPUT = 256
PROMPT = (
    'Select up to three useful facts from these records. Format {"cards":['
    '{"turn":"copied ID","quote":"5 to 18 consecutive exact words"}]}. '
    "Include only verbatim spans from one listed turn, no rewriting and no repeats. "
    "Prefer concrete events, people, preferences, plans or places. Return JSON only."
)


def extract_objects(text):
    """A complete typed object can survive a truncated outer array."""
    decoder = json.JSONDecoder()
    extracted = []
    cursor = 0
    while cursor < len(text) and len(extracted) < MAX_PROPOSALS:
        offset = text.find("{", cursor)
        if offset < 0:
            break
        cursor = offset + 1
        try:
            value, size = decoder.raw_decode(text[offset:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.keys() == {"turn", "quote"}:
            extracted.append(value)
            cursor = offset + size
    return extracted


def validated_base(sources):
    summary = read_json(BASE / "write-summary.json")
    records = rows(BASE / "write-batches.local.jsonl")
    if sha(records) != summary["compiled_index_sha"]:
        raise ValueError("Original qualified card write archive changed")
    template = {
        sha([g, *(u.id for u in part)]): (g, part)
        for g, units in sources.items()
        for part in cards.batches(units)
    }
    if len(template) != len(records) or set(template) != {r["key"] for r in records}:
        raise ValueError("Original batch identities differ from source-only reconstruction")
    return records, template, summary


def repair(sources):
    prior, template, summary = validated_base(sources)
    failures = [r["key"] for r in prior if r["status"] != "ok"]
    lock = {
        "base_write_summary_sha": sha(summary),
        "original_failed_parents": failures,
        "failed_source_turns": sum(len(template[k][1]) for k in failures),
        "repair_max_turns": LIMIT,
        "max_output_tokens": MAX_OUTPUT,
        "max_cards": MAX_PROPOSALS,
        "prompt_sha": sha(PROMPT),
        "mode": "lfm_small_batch_exact_literal",
        "preserve_all_original_qualified_cards": True,
        "partial_output": "Salvage complete JSON card objects, then original literal checks.",
    }
    cards.frozen(OUT / "write-freeze.json", lock)
    output_path = OUT / "write-batches.local.jsonl"
    existing = {r["key"]: r for r in rows(output_path)}
    added = []
    for parent in failures:
        group, units = template[parent]
        for start in range(0, len(units), LIMIT):
            part = units[start : start + LIMIT]
            key = sha([parent, *(u.id for u in part)])
            if key in existing:
                added.append(existing[key])
                continue
            source = "\n".join(
                json.dumps({"turn": u.id, "text": cards.raw(u)}, ensure_ascii=False) for u in part
            )
            start_time = time.perf_counter()
            result = cards.local_http(
                "/v1/chat/completions",
                {
                    "temperature": 0,
                    "max_tokens": MAX_OUTPUT,
                    "messages": [
                        {"role": "system", "content": PROMPT},
                        {"role": "user", "content": source},
                    ],
                    "response_format": {"type": "json_object"},
                    "seed": 31,
                },
            )
            received = result["choices"][0]["message"]["content"] or ""
            status = "whole_json"
            try:
                decoded = json.loads(received)["cards"]
                if not isinstance(decoded, list):
                    raise TypeError("Expected list")
            except (ValueError, TypeError, KeyError):
                decoded, status = extract_objects(received), "partial_objects"
            admitted, rejected = cards.qualify(decoded, {u.id: u for u in part})
            record = {
                "key": key,
                "parent": parent,
                "group": group,
                "turns": len(part),
                "model_candidates": len(decoded),
                "accepted": admitted,
                "rejected": rejected,
                "status": status,
                "input_tokens": result["usage"]["prompt_tokens"],
                "output_tokens": result["usage"]["completion_tokens"],
                "seconds": time.perf_counter() - start_time,
                "finish_reason": result["choices"][0]["finish_reason"],
            }
            append(output_path, record)
            added.append(record)
            if len(added) % 12 == 0:
                print(f"Repair completed {len(added)} small batches", flush=True)
    if set(failures) != {b["parent"] for b in added}:
        raise ValueError("Not all originally failed write batches were repaired")
    if sum(len(template[k][1]) for k in failures) != sum(r["turns"] for r in added):
        raise ValueError("Original and repair source turn coverage differ")
    stats = {}
    for group in cards.GROUPS:
        g_base = [r for r in prior if r["group"] == group]
        g_repair = [r for r in added if r["group"] == group]
        original = {(c["turn"], c["quote"]) for r in g_base for c in r["accepted"]}
        repair_cards = {(c["turn"], c["quote"]) for r in g_repair for c in r["accepted"]}
        union = original | repair_cards
        rejected = Counter()
        for r in g_repair:
            rejected.update(r["rejected"])
        stats[group] = {
            "failed_parents_retried": len({r["parent"] for r in g_repair}),
            "retry_batched_turns": sum(r["turns"] for r in g_repair),
            "retry_batches": len(g_repair),
            "status": dict(Counter(r["status"] for r in g_repair)),
            "repair_batches_with_no_qualified_object": sum(not r["accepted"] for r in g_repair),
            "original_cards": len(original),
            "new_unique_cards": len(union - original),
            "combined_cards": len(union),
            "combined_unique_supporting_turns": len({ident for ident, _ in union}),
            "original_unique_supporting_turns": len({ident for ident, _ in original}),
            "rejected": dict(rejected),
            "proposed": sum(r["model_candidates"] for r in g_repair),
            "repair_input_tokens": sum(r["input_tokens"] for r in g_repair),
            "repair_output_tokens": sum(r["output_tokens"] for r in g_repair),
            "repair_write_seconds": sum(r["seconds"] for r in g_repair),
        }
    combined = prior + added
    write_summary = {
        "base_write_summary_sha": sha(summary),
        "repair_write_freeze_sha": sha(lock),
        "compiled_index_sha": sha(combined),
        "groups": stats,
        "provider_spend": 0,
        "repair_result_sha": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    cards.frozen(OUT / "write-summary.json", write_summary)
    return combined


def main():
    OUT.mkdir(exist_ok=True)
    sources = cards.source_only()
    cards.OUT = OUT
    cards.PACKET_ARMS = ("write_time_cards",)
    with cards.runtime():
        combined = repair(sources)
        cards.build_packets(sources, combined, "lfm")


if __name__ == "__main__":
    main()
