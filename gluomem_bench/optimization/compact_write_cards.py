"""Local write-time source-card qualification and frozen matched evidence packing."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit

from gluomem_bench.bench.adapters import make_adapter
from gluomem_bench.config import load_config

from . import campaign
from . import scale_native_bridge as bridge
from . import scale_native_replay as native
from . import scaled_rank as rank
from .chrono_reader import read_json, rows, sha
from .decision_reader import append
from .multitask_data import ContextUnit, _turn_units

OUT = bridge.OUT.parent.parent / "compact-261203/cards"
MODEL_NAME = "LFM2.5-8B-A1B-UD-Q8_K_XL.gguf"
MODEL_REVISION = "37563684c4a625e9958906fd924e15095cf9c896"
MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--LFM2.5-8B-A1B-GGUF/snapshots"
    / MODEL_REVISION
    / MODEL_NAME
)
PORT = 18745
ARGUMENTS = (
    "--host",
    "127.0.0.1",
    "--port",
    str(PORT),
    "-ngl",
    "99",
    "-c",
    "3072",
    "-np",
    "1",
    "--no-webui",
    "--reasoning-budget",
    "0",
    "-b",
    "256",
    "-ub",
    "128",
)
PROMPT = (
    "Create an index of concrete facts and events from the following sequential dialogue "
    "records. Select at most eight independently useful concrete facts. Prefer personal events, "
    "specific people, places, commitments, and preferences. Ignore greetings, vague responses, "
    "and questions without a fact. Return JSON object with key cards, an array of objects with "
    "keys turn and quote. Copy turn exactly. Copy quote as a contiguous VERBATIM span of 5 to "
    "18 words from that turn. Do not rewrite or combine spans. No text outside the JSON object."
)
MAX_GEN = 420
TOKENS = 768
CARD_TOKENS = 384
MAX_BYTES = 4096
GROUPS = ("conv-44", "conv-47")
PACKET_ARMS = ("token_matched_passages", "write_time_cards")


def local_http(path, data=None, *, timeout=120):
    if urlsplit(path).scheme or not path.startswith("/"):
        raise ValueError("Only local inference paths are admitted")
    conn = HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        conn.request(
            "POST" if data is not None else "GET",
            path,
            json.dumps(data, ensure_ascii=False).encode() if data is not None else None,
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        payload = json.loads(response.read())
        if response.status != 200:
            raise ValueError(f"Local runtime returned {response.status} on {path}")
        return payload
    finally:
        conn.close()


@contextmanager
def runtime():
    with (OUT / "llama-server.log").open("w", encoding="utf8") as log:
        process = subprocess.Popen(
            ["llama-server", "-m", str(MODEL), *ARGUMENTS],
            stdout=log,
            stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
        try:
            for _ in range(120):
                if process.poll() is not None:
                    raise RuntimeError("Offline llama-server exited before readiness")
                try:
                    local_http("/health", timeout=1)
                    break
                except (OSError, ValueError):
                    time.sleep(0.5)
            else:
                raise TimeoutError("Offline llama-server never became reachable on loopback")
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)


def source_only():
    cfg = load_config(
        {"dspy.model": "deepseek-flash", "benchmark.datasets_dir": str(native.ARCHIVE / "data")}
    )
    adapter = make_adapter("locomo", cfg)
    adapter.verify()
    if adapter.sha != native.DATASET_HASH:
        raise ValueError("Pinned public source hash differs")
    return {
        conv.conv_id: _turn_units(conv)
        for conv in adapter.conversations()
        if conv.conv_id in GROUPS
    }


def raw(unit):
    return unit.text.split(": ", 1)[-1]


def batches(units):
    part, size, session = [], 0, None
    for unit in units:
        n = len(raw(unit).encode())
        if part and (len(part) >= 18 or size + n > 4500 or unit.session_id != session):
            yield tuple(part)
            part, size = [], 0
        part.append(unit)
        size += n
        session = unit.session_id
    if part:
        yield tuple(part)


def protocol(sources, mode):
    return {
        "source_hash": native.DATASET_HASH,
        "histories": {
            group: {"turns": len(units), "sha": sha([u.id + "\t" + u.text for u in units])}
            for group, units in sources.items()
        },
        "write_policy": mode,
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "runtime_flags": list(ARGUMENTS),
        "prompt_sha": sha(PROMPT),
        "max_generation_tokens": MAX_GEN,
        "temperature": 0,
        "qualification": "Exact contiguous source quote, 5-18 words, verified turn in batch.",
        "read_budget": {
            "local_LFM_tokenizer": TOKENS,
            "card_token_subcap": CARD_TOKENS,
            "utf8_bytes": MAX_BYTES,
        },
        "retirement": (
            "A card is served only if its exact source turn and qualifying literal quote "
            "are still eligible in the current source map."
        ),
    }


def frozen(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen card artifact changed at {path.name}")
    else:
        campaign.write_json(path, value)


def qualify(candidates, by_id):
    cards, rejected = {}, Counter()
    for value in candidates[:8]:
        if not isinstance(value, dict):
            rejected["malformed_card"] += 1
            continue
        ident, quote = value.get("turn"), value.get("quote")
        if not isinstance(ident, str) or ident not in by_id:
            rejected["unverified_turn_pointer"] += 1
            continue
        if not isinstance(quote, str) or not 5 <= len(quote.split()) <= 18:
            rejected["quote_length_or_type"] += 1
            continue
        if quote not in raw(by_id[ident]) or "\n" in quote:
            rejected["unsupported_quote"] += 1
            continue
        cards.setdefault((ident, quote), {"turn": ident, "quote": quote})
    rejected["excess_cards"] += max(0, len(candidates) - 8)
    return list(cards.values()), dict(rejected)


def extractive(part):
    """Deterministic exact-clause fallback for an incompatible local runtime."""
    scored = []
    for unit in part:
        for match in re.finditer(r"[^.!?]+[.!?]?", raw(unit)):
            clause = match.group().strip()
            words = clause.split()
            if 5 <= len(words) <= 18 and clause[-1] != "?":
                scored.append((len(set(rank._terms(clause))), unit.id, clause))
    return [
        {"turn": ident, "quote": clause} for _, ident, clause in sorted(scored, reverse=True)[:8]
    ]


def write_index(sources, mode):
    lock = protocol(sources, mode)
    frozen(OUT / "write-freeze.json", lock)
    destination = OUT / "write-batches.local.jsonl"
    done = {r["key"]: r for r in rows(destination)}
    seen = []
    for group, units in sources.items():
        for part in batches(units):
            key = sha([group, *(u.id for u in part)])
            if key in done:
                seen.append(done[key])
                continue
            by_id = {u.id: u for u in part}
            tokens, output, status = 0, 0, "ok"
            start = time.perf_counter()
            if mode == "lfm":
                transcript = "\n".join(
                    json.dumps({"turn": u.id, "text": raw(u)}, ensure_ascii=False) for u in part
                )
                result = local_http(
                    "/v1/chat/completions",
                    {
                        "temperature": 0,
                        "max_tokens": MAX_GEN,
                        "messages": [
                            {"role": "system", "content": PROMPT},
                            {"role": "user", "content": transcript},
                        ],
                        "response_format": {"type": "json_object"},
                        "seed": 31,
                    },
                )
                usage = result["usage"]
                tokens, output = usage["prompt_tokens"], usage["completion_tokens"]
                choice = result["choices"][0]
                try:
                    cards = json.loads(choice["message"]["content"])["cards"]
                    if not isinstance(cards, list):
                        raise ValueError("Card array missing")
                except (ValueError, TypeError, KeyError):
                    cards, status = [], "truncated_or_invalid"
            else:
                cards = extractive(part)
            qualified, rejected = qualify(cards, by_id)
            record = {
                "key": key,
                "group": group,
                "turns": len(part),
                "model_candidates": len(cards),
                "accepted": qualified,
                "rejected": rejected,
                "status": status,
                "input_tokens": tokens,
                "output_tokens": output,
                "seconds": time.perf_counter() - start,
            }
            append(destination, record)
            seen.append(record)
            if len(seen) % 6 == 0:
                print(
                    "Write batches",
                    len(seen),
                    "qualified",
                    sum(len(r["accepted"]) for r in seen),
                    flush=True,
                )
    results = {}
    for group in GROUPS:
        records = [r for r in seen if r["group"] == group]
        rejected = Counter()
        for row in records:
            rejected.update(row["rejected"])
        results[group] = {
            "writes": len(records),
            "source_turns": sum(r["turns"] for r in records),
            "proposed": sum(r["model_candidates"] for r in records),
            "qualified": sum(len(r["accepted"]) for r in records),
            "rejected": dict(rejected),
            "invalid_batches": sum(r["status"] != "ok" for r in records),
            "input_tokens": sum(r["input_tokens"] for r in records),
            "output_tokens": sum(r["output_tokens"] for r in records),
            "write_wall_seconds": sum(r["seconds"] for r in records),
        }
    summary = {
        "write_manifest_sha": sha(lock),
        "compiled_index_sha": sha(seen),
        "provider_spend": 0,
        "groups": results,
        "write_mode": mode,
    }
    frozen(OUT / "write-summary.json", summary)
    return seen


def token_encoder(mode):
    cache = {}

    def count(text):
        if text not in cache:
            if mode == "lfm":
                cache[text] = len(
                    local_http("/tokenize", {"content": text, "add_special": False})["tokens"]
                )
            else:
                # Conservative repeatable local proxy, shared by both fallback arms.
                cache[text] = len(re.findall(r"\w+|[^\w\s]", text))
        return cache[text]

    return count


def render_card(unit, quote):
    speaker = unit.text.partition(": ")[0]
    timestamp = f"[{unit.timestamp.date()}] " if unit.timestamp else ""
    return timestamp + (f"{speaker}: " if ": " in unit.text else "") + quote


def card_index(units, accepted):
    source = {u.id: u for u in units}
    found = []
    for row in accepted:
        unit = source.get(row["turn"])
        if unit is None or row["quote"] not in raw(unit):
            continue
        found.append(
            ContextUnit(
                f"{unit.id}-{sha(row)[:8]}",
                render_card(unit, row["quote"]),
                session_id=unit.session_id,
            )
        )
    return tuple(found)


def ranking(context, queries):
    hits = rank._rank_group(context, queries, ("char",))
    return {
        query: [
            i
            for i, _ in sorted(
                h["char"].hits(),
                key=lambda pair: (-pair[1] / context.sizes[pair[0]] ** 0.5, pair[0]),
            )
        ]
        for query, h in hits.items()
    }


def pack(units, ordered, count, *, prefix=(), used_tokens=0, cap=TOKENS):
    lines = list(prefix)
    size = sum(len((line + "\n").encode()) for line in lines)
    taken = []
    current = set(lines)
    for index in ordered:
        text = units[index].text
        if text in current:
            continue
        step = len((text + "\n").encode())
        t = count(text + "\n")
        if size + step <= MAX_BYTES and used_tokens + t <= cap:
            size += step
            used_tokens += t
            taken.append(index)
            current.add(text)
    lines.extend(units[i].text for i in sorted(taken))
    return lines, used_tokens


def build_packets(sources, writes, mode):
    # Questions are first opened after write-freeze and the qualified index are sealed.
    from .compact_sdk_comparison import history_data

    roster, _, _, _ = history_data()
    count = token_encoder(mode)
    records = []
    for group in GROUPS:
        source = sources[group]
        cards = card_index(
            source, [c for b in writes if b["group"] == group for c in b["accepted"]]
        )
        raw_history = rank._History.build(rank._dated(source))
        card_history = rank._History.build(cards)
        cases = [s for s in roster.values() if s.conv_id == group]
        query_set = tuple(dict.fromkeys(s.question for s in cases))
        start = time.perf_counter()
        raw_hits = ranking(raw_history, query_set)
        card_hits = ranking(card_history, query_set)
        index_ms = (time.perf_counter() - start) * 1000
        # Cache per-line tokenization before measuring pack service time.
        for unit in raw_history.units + card_history.units:
            count(unit.text + "\n")
        for sample in cases:
            query = sample.question
            for arm in PACKET_ARMS:
                start = time.perf_counter()
                initial, initial_tokens = [], 0
                if arm == "write_time_cards":
                    initial, initial_tokens = pack(cards, card_hits[query], count, cap=CARD_TOKENS)
                lines, _ = pack(
                    raw_history.units,
                    raw_hits[query],
                    count,
                    prefix=initial,
                    used_tokens=initial_tokens,
                )
                packet = "".join(line + "\n" for line in lines)
                while lines and count(packet) > TOKENS:
                    lines.pop()
                    packet = "".join(line + "\n" for line in lines)
                if len(packet.encode()) > MAX_BYTES:
                    raise ValueError("Card evidence exceeds hard UTF-8 cap")
                records.append(
                    {
                        "group": group,
                        "id": str(sample.id),
                        "arm": arm,
                        "text": packet,
                        "packet_sha": sha(packet),
                        "bytes": len(packet.encode()),
                        "local_tokens": count(packet),
                        "budget": MAX_BYTES,
                        "card_lines": min(len(initial), len(lines)),
                        "latency_ms": (time.perf_counter() - start) * 1000,
                        "shared_rank_batch_ms": index_ms,
                    }
                )
    path = OUT / "packets.local.jsonl"
    raw_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    path.write_text(raw_text, encoding="utf-8")
    frozen(
        OUT / "packet-freeze.json",
        {
            "read_budget_local_tokens": TOKENS,
            "max_bytes": MAX_BYTES,
            "tokenizer": "LFM GGUF" if mode == "lfm" else "word-and-punctuation proxy",
            "write_summary_sha": sha(read_json(OUT / "write-summary.json")),
            "packet_archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "packet_receipts": [{k: v for k, v in r.items() if k != "text"} for r in records],
        },
    )


def run(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    sources = source_only()
    if mode == "lfm":
        with runtime():
            writes = write_index(sources, mode)
            build_packets(sources, writes, mode)
    else:
        writes = write_index(sources, mode)
        build_packets(sources, writes, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lfm", "extractive"), default="lfm")
    run(parser.parse_args().mode)
