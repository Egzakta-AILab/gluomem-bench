"""Check panel freeze, replay joins, provenance, and acquisition timings."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_bytes())


def indexed(name):
    rows = [json.loads(line) for line in (HERE / name).read_bytes().splitlines()]
    result = {row["id"]: row for row in rows}
    assert len(rows) == len(result)
    return result


def digest(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


def p95(samples):
    return sorted(samples)[math.ceil(.95 * len(samples)) - 1]


def main():
    freeze = load("freeze.json")
    for path, expected in freeze["sha256"].items():
        assert digest(path) == expected
    assert load("source-first/manifest.json")["panel_sha256"] == digest("holdout.json")
    assert load("second-native-manifest.json")["packet_sha256"] == digest("second-native.jsonl")
    assert load("source-first/usage.json") == dict(calls=0, input_tokens=0, output_tokens=0, usd=0)
    gold = load("holdout-gold.json")
    original = indexed("source-first/packets.jsonl")
    second = indexed("second-native.jsonl")
    sources = indexed("source-first/sources.jsonl")
    assert set(original) == set(second) == set(sources) == set(gold)
    counts = Counter()
    answered = Counter()
    for history in load("holdout.json")["histories"]:
        active, superseded, withdrawn = {}, {}, set()
        for step in history["steps"]:
            op = step["op"]
            if op == "write":
                active[step["source"]] = step["text"]
                continue
            if op == "correct":
                source = step["source"]
                superseded[source] = active[source]
                active[source] = step["text"]
                continue
            if op == "withdraw":
                source = step["source"]
                withdrawn.add(source)
                del active[source]
                continue
            case = step["id"]
            assert step["fields"] == list(gold[case]["values"])
            assert gold[case]["history"] == history["id"]
            for arm, packet, limit in (("primary", original[case], 1536), ("second", second[case], 4096)):
                assert packet["status"] == "ok"
                assert len(packet["text"].encode("utf-8")) <= limit
                assert packet["latency_ms"] >= 0
                counts[arm + "_empty"] += int(not packet["text"])
                for item in packet["evidence"]:
                    assert item["verified"] and item["id"] not in withdrawn
                    assert item["time"] <= step["time"]
                    historical = item["text"].startswith("Superseded historical evidence")
                    expected = superseded if historical else active
                    assert item["raw"] in expected[item["id"]]
                    counts[arm + "_historical_evidence_items"] += int(historical)
                for label in gold[case]["values"].values():
                    if label is not None:
                        answered[arm + "_nonnull_slots_substring"] += int(
                            label.casefold() in packet["text"].casefold()
                        )
            first_lines = set(original[case]["text"].splitlines())
            second_lines = set(second[case]["text"].splitlines())
            counts["requests_with_novel_second_lines"] += int(bool(second_lines - first_lines))
            if gold[case]["task"] == "erased":
                for forbidden in gold[case]["forbidden"]:
                    assert all(forbidden.casefold() not in arm[case]["text"].casefold()
                               for arm in (original, second, sources) if "text" in arm[case])
                    assert all(forbidden.casefold() not in item["raw"].casefold()
                               for item in sources[case]["evidence"])
                counts["erased_requests_checked"] += 1

    timings = {
        name: {stat: fn([row["latency_ms"] for row in arm.values()])
               for stat, fn in (("median", median), ("p95", p95))}
        for name, arm in (("primary", original), ("second", second))
    }
    with (HERE / "acquisition-audit.json").open("x", encoding="utf-8") as stream:
        json.dump({
            "requests": len(gold),
            "verified_chronology_and_freeze": True,
            "counts": dict(counts),
            "text_substring_diagnostic_not_accuracy": dict(answered),
            "primary_packet_sha256": digest("source-first/packets.jsonl"),
            "lookup_ms": timings,
            "api_calls": 0,
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
