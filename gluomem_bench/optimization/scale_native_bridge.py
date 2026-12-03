"""Matched bridge between frozen offline passage search and native LoCoMo evidence."""

import argparse
import hashlib
import json
import random
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from decimal import Decimal
from math import sqrt
from pathlib import Path
from statistics import fmean, quantiles
from time import perf_counter

from gluomem_bench.bench.adapters import make_adapter
from gluomem_bench.bench.suite_campaign import reader_messages
from gluomem_bench.config import load_config

from . import campaign, unified_public
from . import scale_native_replay as native
from . import scaled_rank as rank
from .chrono_reader import read_json, rows, sha
from .multitask_data import _turn_units
from .scale_retrieval import CHAR
from .scaled_campaign_report import _meter_rows

OUT = native.OUT.parent / "bridge"
CAP = 300_000
RUN = "dec03-scale-locomo-native-bridge-v1"
FUSION_NATIVE_BYTES = 2048
PACKET_BYTES = 4096
NEW_ARMS = ("char_density", "native_char_fusion")


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive47():
    cfg = load_config(
        {"dspy.model": "deepseek-flash", "benchmark.datasets_dir": str(native.ARCHIVE / "data")}
    )
    adapter = make_adapter("locomo", cfg)
    adapter.verify()
    if adapter.sha != native.DATASET_HASH:
        raise ValueError("Unexpected LoCoMo source release")
    convs = {c.conv_id: c for c in adapter.conversations()}
    samples = {str(s.id): s for s in adapter.load() if s.conv_id in {"conv-47", "conv-44"}}
    store = native.ARCHIVE / "native-comparison/gluomem/conv-47/locomo-human"
    ingest = read_json(store / "stores/conv-47.ingest.json")
    if not ingest["complete"] or ingest["dataset_sha256"] != native.DATASET_HASH:
        raise ValueError("Native source-ingestion receipt identity changed")
    receipts = {r["event_id"]: r for r in ingest["committed_receipts"]}
    path = store / "stores/conv-47.mind"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        persisted = {
            e: (json.loads(p), h)
            for e, p, h in db.execute(
                "select event_id,payload_json,payload_hash from source_events"
            )
        }
        frames = {v for (v,) in db.execute("select content from memory_frames")}
    template = next(p for p, _ in persisted.values() if p)
    scrubbed = set()
    for session in convs["conv-47"].sessions:
        event = f"conv-47:session:{session.index}"
        old, digest = persisted[event]
        receipt = receipts[event]
        timestamp = session.date_time.isoformat()
        rebuilt = template | {
            "event_id": event,
            "event_time": timestamp,
            "source_ref": receipt["source_ref"],
            "messages": [
                {
                    "message_id": str(t.dia_id),
                    "role": "user",
                    "timestamp": timestamp,
                    "content": f"[{timestamp}] {t.speaker}: {t.text}",
                }
                for t in session.turns
            ],
        }
        candidate = hashlib.sha256(
            json.dumps(rebuilt, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if candidate != digest or candidate != receipt["payload_hash"] or old and old != rebuilt:
            raise ValueError(f"Native source parity failed at {event}")
        if not old or "_redacted" in old:
            scrubbed.add(f"conv-47:{session.index}")
    if len(persisted) != len(convs["conv-47"].sessions):
        raise ValueError("Native conv-47 event count differs from pinned source")
    native_plan = read_json(native.OUT / "freeze.json")
    original = {str(r["id"]): r["evidence"] for r in rows(store / "reader-evidence.jsonl")}
    checked = [r for r in native_plan["entries"] if r["arm"] == "gluomem"]
    if len(checked) != 150:
        raise ValueError("Original native question count changed")
    packets = {}
    for row in checked:
        text = native.evidence_cap(original[row["id"]])
        if sha(text) != row["packet_sha"]:
            raise ValueError("Archived conv-47 packet does not match frozen comparison")
        # Strip the display timestamp and verify each line is an archived native frame.
        clean = [line for line in text.splitlines() if re.sub(r"^\[[^]]+\] ", "", line) in frames]
        if len(clean) != len(text.splitlines()):
            raise ValueError("A conv-47 GluoMem packet line lacks its archived frame")
        packets[row["id"]] = {"gluomem": text}
    return (
        samples,
        convs,
        packets,
        scrubbed,
        {
            "dataset_sha256": adapter.sha,
            "verified_committed_source_events": len(persisted),
            "scrubbed_events": len(scrubbed),
            "reconstructed_scrubbed_payloads_from_pinned_public_input": len(scrubbed),
            "original_native_questions": len(packets),
            "archived_native_packet_archive_sha256": file_sha(store / "reader-evidence.jsonl"),
            "source_receipt_sha256": file_sha(store / "stores/conv-47.ingest.json"),
        },
    )


def archive44(conv):
    base = read_json(unified_public.OUT / "freeze.json")
    original = read_json(unified_public.OUT / "inputs/holdout.json")
    if sha(original) != base["corpus_hash"]:
        raise ValueError("Unified native source changed")
    histories = [h for h in original["histories"] if h["id"] == "public-locomo"]
    family = next(x for x in base["families"] if x["dataset"] == "locomo")
    if family["group"] != "conv-44" or len(histories) != 1:
        raise ValueError("Unexpected native LoCoMo source")
    admitted = [s for s in histories[0]["steps"] if s["op"] == "write"]
    units = _turn_units(conv)
    expected, kept = unified_public.documents(units, 256 * 1024)
    if expected != [s["text"] for s in admitted] or len(kept) != len(units):
        raise ValueError("Conv-44 public input differs from archived native writes")
    source_map = {s["source"]: s["text"] for s in admitted}
    metadata = read_json(native.OUT / "expanded-native-freeze.json")
    freeze = read_json(native.OUT / "expanded-packet-freeze.json")
    verify = read_json(native.OUT / "expanded-parity.json")
    for arm in ("gluo", "mem0", "cognee"):
        check = verify[f"public-locomo/{arm}"]
        if not check["exact"] or check["exact"] != check["original"]:
            raise ValueError("Archived prior native packet parity failed")
    roster = {
        k: v["example"]
        for k, v in metadata["cases"].items()
        if v["dataset"] == "locomo" and v["group"] == "conv-44"
    }
    packets = defaultdict(dict)
    for row in rows(native.OUT / "acquired-packets.local.jsonl"):
        if row["id"] not in roster:
            continue
        if sha(row["text"]) != freeze["packets"][f"{row['id']}/{row['arm']}"]:
            raise ValueError("Conv-44 archived packet hash mismatch")
        arm = "gluomem" if row["arm"] == "gluo" else row["arm"]
        if arm == "gluomem":
            for line in row["text"].splitlines():
                fields = line.split(" | ", 5)
                source, *_ = json.loads(fields[0].removeprefix("Source "))
                text = json.loads(fields[-1])
                if text not in source_map[source]:
                    raise ValueError("Conv-44 GluoMem line is outside its admitted source")
        packets[roster[row["id"]]][arm] = row["text"]
    if len(packets) != 48 or any(len(p) != 3 for p in packets.values()):
        raise ValueError("Unexpected conv-44 native roster")
    return packets, {
        "source_units": len(units),
        "exact_matched_source_documents": len(admitted),
        "original_native_questions": 48,
        "native_packet_freeze_sha256": file_sha(native.OUT / "expanded-packet-freeze.json"),
    }


def char_pack(history, ranking, budget, *, excluded=()):
    # Same ranking and byte-density policy as the winning 192-case public control.
    order = sorted(ranking.hits(), key=lambda hit: (-hit[1] / sqrt(history.sizes[hit[0]]), hit[0]))
    indices, used = [], 0
    for index, _ in order:
        if used + history.sizes[index] <= budget:
            if history.units[index].text in excluded:
                continue
            indices.append(index)
            used += history.sizes[index]
            if used + history.min_size > budget:
                break
    return "".join(f"{history.units[i].text}\n" for i in sorted(indices)), indices


def prefix(text):
    chosen = []
    used = 0
    for line in text.splitlines():
        size = len(line.encode()) + bool(chosen)
        if used + size > FUSION_NATIVE_BYTES:
            break
        if line:
            chosen.append(line)
            used += size
    return "\n".join(chosen)


def freeze():
    samples, convs, old47, scrubbed, info47 = archive47()
    old44, info44 = archive44(convs["conv-44"])
    controls47, _ = native.freeze()
    controls47_hash = sha(controls47)
    entries, jobs, timings = [], {}, {}
    for group, old in (("conv-47", old47), ("conv-44", old44)):
        history = rank._History.build(rank._dated(_turn_units(convs[group])))
        index_start = perf_counter()
        queries = tuple(dict.fromkeys(samples[ident].question for ident in old))
        index = rank._rank_group(history, queries, ("char",))
        index_ms = (perf_counter() - index_start) * 1000
        timings[group] = {"batch_rank_ms": index_ms, "offline_pack_ms": defaultdict(list)}
        for ident, prior in old.items():
            sample = samples[ident]
            ranked = index[sample.question]["char"]
            start = perf_counter()
            pure, pure_idx = char_pack(history, ranked, PACKET_BYTES)
            timings[group]["offline_pack_ms"]["char_density"].append(
                (perf_counter() - start) * 1000
            )
            if pure != rank._pack(history, (ranked,), CHAR).text:
                raise ValueError("Bridge char packing diverged from frozen winning policy")
            start = perf_counter()
            source = prefix(prior["gluomem"])
            sep_size = bool(source)
            char, fused_idx = char_pack(
                history,
                ranked,
                PACKET_BYTES - len(source.encode()) - sep_size,
                excluded=set(source.splitlines()),
            )
            fused = "\n".join(text for text in (source, char) if text)
            timings[group]["offline_pack_ms"]["native_char_fusion"].append(
                (perf_counter() - start) * 1000
            )
            bridge = {"char_density": (pure, pure_idx), "native_char_fusion": (fused, fused_idx)}
            if group == "conv-44":
                bridge.update({name: (text, []) for name, text in prior.items()})
            for arm, (packet, indices) in bridge.items():
                n = len(packet.encode())
                if n > PACKET_BYTES:
                    raise ValueError("Bridge packet exceeded approved excerpt cap")
                data = reader_messages(sample.reader_question, packet)
                request = sha([group, ident, arm, data])
                jobs[request] = sample, data
                scrub_idx = [i for i in indices if history.units[i].session_id in scrubbed]
                entries.append(
                    {
                        "group": group,
                        "id": ident,
                        "arm": arm,
                        "category": sample.category_name,
                        "request": request,
                        "bytes": n,
                        "packet_sha": sha(packet),
                        "selected_turns": len(indices),
                        "scrubbed_session_turns": len(scrub_idx),
                        "scrubbed_session_turn_text_bytes": sum(
                            history.sizes[i] - 1 for i in scrub_idx
                        ),
                    }
                )
    manifest = {
        "model": campaign.STUDENT,
        "data_collection": "deny",
        "cap_microusd": CAP,
        "reader_tokens": 512,
        "judge_tokens": 256,
        "judge_sha": sha(native.JUDGE),
        "max_evidence_bytes": PACKET_BYTES,
        "fusion_native_budget_bytes": FUSION_NATIVE_BYTES,
        "fusion_pack": "Whole native lines up to half; independent char-density fills remainder.",
        "char_reference_policy_file": file_sha(Path(__file__).with_name("scale_retrieval.py")),
        "common_reader_native_reference_freeze": controls47_hash,
        "source_parity": {"conv-47": info47, "conv-44": info44},
        "entries": entries,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "freeze.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("Bridge plan changed after freeze")
    if not path.exists():
        campaign.write_json(path, manifest)
        campaign.write_json(OUT / "offline-timing.json", timings)
    return manifest, jobs


def bootstrap(pairs):
    rng = random.Random(158)
    values = [first - second for first, second in pairs]
    if not values:
        return None
    draws = [fmean(rng.choices(values, k=len(values))) for _ in range(5000)]
    ci = quantiles(draws, n=40)
    return {
        "pairs": len(values),
        "delta": fmean(values),
        "ci95_question_bootstrap": [ci[0], ci[-1]],
        "wins_ties_losses": [values.count(d) for d in (1, 0, -1)],
    }


def audit_reader_receipts(jobs):
    """Match each provider reader envelope to its exact frozen request."""
    rates = campaign.STUDENT_RATES
    expected = {}
    for signature, (_, messages) in jobs.items():
        body = {
            "model": campaign.STUDENT,
            "messages": messages,
            "max_tokens": 512,
            "temperature": 0,
            "reasoning": {"enabled": False},
            "provider": {
                "data_collection": "deny",
                "max_price": {
                    "prompt": float(rates.input),
                    "completion": float(rates.output),
                    "request": 0,
                },
            },
        }
        expected[hashlib.sha256(signature.encode()).hexdigest()] = hashlib.sha256(
            json.dumps(body, sort_keys=True).encode()
        ).hexdigest()
    uri = campaign.DEFAULT_LEDGER.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        receipts = db.execute(
            """SELECT usage.candidate_hash, usage.payload_hash, calls.actual
               FROM optimization_usage AS usage JOIN calls USING (id)
               WHERE usage.run=? AND usage.stage='scale-native.answer'""",
            (RUN,),
        ).fetchall()
    paid = {signature: digest for signature, digest, _ in receipts}
    if paid != expected or len(receipts) != len(expected):
        raise ValueError("A metered bridge reader envelope differs from the frozen plan")
    return {
        "expected_exact_requests": len(expected),
        "metered_readers": len(receipts),
        "settled_readers": sum(cost is not None for _, _, cost in receipts),
    }


def original_stage_fees():
    totals = {}
    for arm, variant in native.ARMS.items():
        path = native.ARCHIVE / "native-comparison" / arm / "conv-47" / variant
        records = rows(path / "calls.jsonl")
        stages = {r["call"]: r["task"] for r in records if r["status"] == "started"}
        settled = defaultdict(list)
        for record in records:
            if record["status"] == "returned":
                settled[stages[record["call"]]].append(record["usage"])
        if sum(map(len, settled.values())) != len(stages):
            raise ValueError("Original native stage fees have missing receipts")
        totals[arm] = {
            stage: {
                "calls": len(receipts),
                "tokens_in": sum(r["prompt_tokens"] for r in receipts),
                "tokens_out": sum(r["completion_tokens"] for r in receipts),
                "receipt_usd": str(sum(Decimal(str(r["cost"])) for r in receipts)),
            }
            for stage, receipts in settled.items()
        }
    return totals


def report(plan, jobs):
    all_grades = {r["request"]: r for r in rows(OUT / "grades.jsonl")}
    if len(all_grades) != len(plan["entries"]):
        raise ValueError("Bridge acquisition incomplete")
    references = {r["request"]: r for r in rows(native.OUT / "grades.jsonl")}
    ref_plan = read_json(native.OUT / "freeze.json")
    ledger = defaultdict(list)
    for row in _meter_rows(campaign.DEFAULT_LEDGER, (RUN,)):
        ledger[row["candidate_hash"]].append(row)
    tables = defaultdict(lambda: defaultdict(dict))
    for entry in plan["entries"]:
        tables[entry["group"]][entry["arm"]][entry["id"]] = entry | all_grades[entry["request"]]
    for entry in ref_plan["entries"]:
        tables["conv-47"][entry["arm"]][entry["id"]] = entry | references[entry["request"]]
    summary = {}
    for group, arms in tables.items():
        summary[group] = {}
        category = sorted({r["category"] for cases in arms.values() for r in cases.values()})
        for arm, cases in arms.items():
            traces = [
                trace
                for data in cases.values()
                for trace in ledger.get(hashlib.sha256(data["request"].encode()).hexdigest(), ())
            ]
            by_stage = defaultdict(list)
            for t in traces:
                by_stage[t["stage"].split(".")[-1]].append(t)
            report = {
                "n": len(cases),
                "correct": sum(x["score"] == 1 for x in cases.values()),
                "ungraded": sum(x["score"] is None for x in cases.values()),
                "categories": {
                    cat: {"n": len(corpus), "correct": sum(r["score"] == 1 for r in corpus)}
                    for cat in category
                    if (corpus := [r for r in cases.values() if r["category"] == cat])
                },
                "scrubbed_session_turns": sum(
                    r.get("scrubbed_session_turns", 0) for r in cases.values()
                ),
                "scrubbed_session_turn_text_bytes": sum(
                    r.get("scrubbed_session_turn_text_bytes", 0) for r in cases.values()
                ),
                "selected_char_turns": sum(r.get("selected_turns", 0) for r in cases.values()),
                "total_evidence_bytes": sum(r["bytes"] for r in cases.values()),
                "cost_and_tokens": {
                    stage: {
                        "tokens_in": sum(r["prompt"] or 0 for r in rs),
                        "tokens_out": sum(r["completion"] or 0 for r in rs),
                        "usd_micros": sum(r["actual"] or 0 for r in rs),
                        "p95_ms": native.p95(
                            [r["elapsed_ms"] for r in rs if r["elapsed_ms"] is not None]
                        ),
                    }
                    for stage, rs in by_stage.items()
                },
                "paired": {},
            }
            if arm in NEW_ARMS:
                controls = ["mem0", "gluomem", "cognee"]
                if arm == "native_char_fusion":
                    controls.append("char_density")
                for control in controls:
                    other = arms[control]
                    report["paired"][control] = {
                        label: bootstrap(
                            [
                                (a["score"], other[ident]["score"])
                                for ident, a in cases.items()
                                if (label == "overall" or a["category"] == label)
                                and a["score"] is not None
                                and other[ident]["score"] is not None
                            ]
                        )
                        for label in ["overall", *category]
                    }
            summary[group][arm] = report
    fees = [r for rs in ledger.values() for r in rs]
    result = {
        "fixed_history_arms": summary,
        "acquired_requests": len(all_grades),
        "archived_original_conv47_provider_stage_fees": original_stage_fees(),
        "offline_precomputed_repacking_latency": {
            group: {
                "batch_rank_ms": timing["batch_rank_ms"],
                "pack_p95_ms": {
                    arm: native.p95(samples) for arm, samples in timing["offline_pack_ms"].items()
                },
            }
            for group, timing in read_json(OUT / "offline-timing.json").items()
        },
        "usage": {
            "settled_microusd": sum(r["actual"] or 0 for r in fees),
            "outstanding_microusd": sum(r["held"] for r in fees if r["actual"] is None),
            "calls": len(fees),
        },
        "original_conv47_separate_native_usage": read_json(native.OUT / "result.json")["usage"],
        "original_conv47_separate_native_arm_metrics": read_json(native.OUT / "result.json")[
            "arms"
        ],
        "bootstrap_scope": "Paired question bootstrap conditional on each fixed history.",
        "plan_sha256": sha(plan),
    }
    result["reader_receipt_audit"] = audit_reader_receipts(jobs)
    campaign.write_json(OUT / "result.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "acquire", "report"])
    args = parser.parse_args()
    plan, jobs = freeze()
    if args.phase == "acquire":
        native.OUT = OUT
        native.RUN = RUN
        native.CAP = CAP
        native.acquire(plan, jobs)
    elif args.phase == "report":
        report(plan, jobs)


if __name__ == "__main__":
    main()
