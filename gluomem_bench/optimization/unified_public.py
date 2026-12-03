"""Freeze and score native public histories under the authorized ingestion limits."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from dotenv import dotenv_values

from . import campaign, metering
from .chrono_reader import SECRET_PATH, open_ledger, read_json, rows, sha
from .decision_transfer import BENCH
from .multitask_grading import build_grader
from .multitask_live import SEED, SOURCES, LiveEvaluation, digest, key
from .multitask_objective import objective
from .scaled_outcomes import _Candidate
from .scaled_panels import build_panels
from .scaled_rank import BASE

OUT = BENCH / "autoresearch/unified-261203/public"
INPUT = OUT / "inputs"
LOCAL = Path.home() / "AppData/Local/gluomem-evaluations"
ROOTS = [
    BENCH.parent / "tmp/deepseek-suite-50/data",
    LOCAL / "qwen-suite-20261016/data",
    LOCAL / "comprehensive-20261017/beam",
    LOCAL / "comprehensive-20261017/mab",
]
EPOCH = datetime(2025, 1, 1, tzinfo=UTC)


def dated(unit):
    return (f"[{unit.timestamp.date()}] " if unit.timestamp else "") + unit.text


def documents(units, cap):
    # Split long units at word boundaries when possible; preserve every character.
    result, retained = [], set()
    current, used = "", 0
    for u in units:
        line = dated(u) + "\n"
        if used + len(line.encode()) > cap:
            break
        retained.add(u.id)
        used += len(line.encode())
        while line:
            room = 2100 - len(current.encode())
            if len(line.encode()) <= room:
                current += line
                break
            if current:
                result.append(current)
                current = ""
                continue
            part = line.encode()[:2100].decode("utf8", errors="ignore")
            n = part.rfind(" ") + 1
            n = n if n > len(part) // 2 else len(part)
            result.append(line[:n])
            line = line[n:]
    if current:
        result.append(current)
    assert sum(len(x.encode()) for x in result) == used
    return result, retained


def source_groups(cases):
    grouped = defaultdict(list)
    for c in cases:
        grouped[c.group, id(c.units)].append(c)
    histories = {}
    for (group, _), examples in grouped.items():
        signature = hashlib.sha256()
        for unit in examples[0].units:
            signature.update((dated(unit) + "\n").encode())
        histories.setdefault((group, signature.hexdigest()), []).extend(examples)
    return list(histories.values())


def panel():
    all_cases = build_panels(ROOTS, BENCH)[3]
    mapping, histories, manifest, oracle, by_id = {}, [], [], {}, {}
    for family in SOURCES:
        groups = source_groups([c for c in all_cases if c.dataset == family])

        def order(group):
            return (sum(len((dated(u) + "\n").encode()) for u in group[0].units), group[0].group)

        group = min(groups, key=order)
        source = group[0].units
        size = order(group)[0]
        cap = 96 * 1024 if family == "beam_128k" else 256 * 1024
        docs, kept = documents(source, cap)
        steps = [
            {
                "op": "write",
                "source": f"p{idx:04}",
                "text": d,
                "time": (EPOCH + timedelta(minutes=idx)).isoformat(),
            }
            for idx, d in enumerate(docs)
        ]
        by_task = defaultdict(list)
        for c in sorted(group, key=lambda c: digest("unified-native/" + c.id)):
            by_task[c.task].append(c)
        chosen = [
            v[i]
            for i in range(max(map(len, by_task.values())))
            for _, v in sorted(by_task.items())
            if i < len(v)
        ][:8]
        hname = "public-" + family
        for i, c in enumerate(chosen):
            ident = f"u{len(mapping) + 1:03}"
            by_id[ident] = c
            mapping[ident] = asdict(key(c))
            steps.append(
                {
                    "op": "ask",
                    "id": ident,
                    "query": c.query,
                    "fields": [],
                    "time": (EPOCH + timedelta(minutes=len(docs) + i)).isoformat(),
                }
            )
            support = set(c.support_ids) if c.support_kind == "turn" else set()
            annotated = [dated(u) for u in c.units if u.id in support]
            text = "\n".join(annotated)
            oracle[ident] = {
                "id": ident,
                "text": text if support and len(text.encode()) <= 4096 else "",
                "status": "ok"
                if support and len(annotated) == len(support) and len(text.encode()) <= 4096
                else "unavailable",
                "all_support_ingested": support.issubset(kept) if support else None,
                "support_count": len(support),
            }
        histories.append({"id": hname, "steps": steps})
        manifest.append(
            {
                "dataset": family,
                "group": group[0].group,
                "raw_source_bytes": size,
                "ingested_bytes": sum(len(d.encode()) for d in docs),
                "source_units": len(source),
                "ingested_units": len(kept),
                "pages": len(docs),
                "questions": len(chosen),
            }
        )
    return by_id, {"histories": histories}, {"families": manifest, "cases": mapping}, oracle


def prepare():
    by_id, corpus, manifest, oracle = panel()
    INPUT.mkdir(parents=True, exist_ok=True)
    if any(f["ingested_bytes"] > 256 * 1024 for f in manifest["families"]) or len(by_id) > 32:
        raise ValueError("Transfer cap exceeded")
    manifest["corpus_hash"] = sha(corpus)
    if (OUT / "freeze.json").exists() and read_json(OUT / "freeze.json") != manifest:
        raise ValueError("Frozen roster changed")
    campaign.write_json(INPUT / "holdout.json", corpus)
    campaign.write_json(INPUT / "annotated-evidence.json", oracle)
    campaign.write_json(OUT / "freeze.json", manifest)
    print(manifest["families"])


def gluo():
    from tempfile import TemporaryDirectory
    from time import perf_counter

    from .chrono_gluo import GluoHistory, build_runtime, pack_evidence

    cfg, embedder, extractors = build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    if hasattr(embedder, "_load"):
        embedder._load()
    packets, writes = [], []
    folder = OUT / "gluo"
    folder.mkdir(exist_ok=True)
    corpus = read_json(INPUT / "holdout.json")
    assert sha(corpus) == read_json(OUT / "freeze.json")["corpus_hash"]
    with TemporaryDirectory(dir=INPUT) as temp:
        for h in corpus["histories"]:
            with GluoHistory(
                Path(temp) / (h["id"] + ".mind"), cfg, embedder, extractors, history_id=h["id"]
            ) as memory:
                for s in h["steps"]:
                    start = perf_counter()
                    if s["op"] == "write":
                        memory.apply(s)
                        writes.append(
                            {
                                "group": h["id"],
                                "source": s["source"],
                                "latency_ms": (perf_counter() - start) * 1000,
                            }
                        )
                    else:
                        evidence = pack_evidence(memory.retrieve(s))
                        packets.append(
                            {
                                "id": s["id"],
                                "text": evidence,
                                "status": "ok",
                                "latency_ms": (perf_counter() - start) * 1000,
                            }
                        )
    for filename, payload in (("packets", packets), ("writes", writes)):
        (folder / (filename + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in payload), encoding="utf8"
        )


def load_native(arm, expected, partial):
    folder = OUT / arm
    path = folder / "packets.jsonl"
    paths = [path] if path.exists() else sorted(folder.glob("by-family/*/packets.jsonl"))
    packets = {}
    for p in paths:
        for row in rows(p):
            ident = row["id"]
            if ident not in expected or ident in packets:
                raise ValueError(f"Unexpected or duplicate {arm} request {ident}")
            if not partial or row["status"] == "ok":
                packets[ident] = row
    if not partial and packets.keys() != expected.keys():
        raise ValueError(f"Missing native {arm} packets")
    return packets


def evaluate(*, controls_only=False, partial=False):
    by_id, corpus, manifest, oracle = panel()
    if read_json(OUT / "freeze.json") != {**manifest, "corpus_hash": sha(corpus)}:
        raise ValueError("Source corpus or public case roster changed after acquisition")
    arm_packets = {
        a: load_native(a, by_id, partial)
        for a in (("gluo",) if controls_only else ("gluo", "mem0", "cognee"))
    }
    arm_packets["oracle"] = {k: v for k, v in oracle.items() if v["status"] == "ok"}
    arm_packets["empty"] = {k: {"status": "ok", "text": ""} for k in by_id}
    arm_ids = {k: [i for i in by_id if i in v] for k, v in arm_packets.items()}
    cases = {key(c): i for i, c in by_id.items()}
    phase = "dec03-unified-public-reader"
    ledger = open_ledger(sha([manifest, arm_ids["oracle"], SEED.instructions]), phase, 1_500_000)
    model = metering.MeteredModel(
        role="student",
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"].strip(),
        client=metering.post_json,
        ledger=ledger,
    )
    grader = build_grader(ROOTS, judge_model=campaign.STUDENT)
    rng = random.Random(8391)
    jobs, results = [], {}
    for arm, ps in arm_packets.items():
        folder = OUT / "graded" / arm
        folder.mkdir(parents=True, exist_ok=True)
        fingerprints = {ident: sha([p["status"], p["text"]]) for ident, p in ps.items()}
        if (folder / "packets.json").exists():
            previous = read_json(folder / "packets.json")
            if any(fingerprints.get(i) != value for i, value in previous.items()):
                raise ValueError("Published packet changed after dispatch")
        campaign.write_json(folder / "packets.json", fingerprints)

        def pack(c, _, ps=ps):
            data = ps[cases[key(c)]]["text"]
            if len(data.encode()) > 4096:
                raise ValueError("Native packet exceeds shared ceiling")
            return Packet(data)

        ev = LiveEvaluation(
            model, grader, folder, packet_factory=pack, arm=arm, record_failures=True
        )
        prev = {(r["dataset"], r["example"]) for r in rows(folder / "trials.jsonl")}
        for i in arm_ids[arm]:
            if (by_id[i].dataset, by_id[i].id) not in prev and ps[i]["status"] == "ok":
                jobs.append((ev, by_id[i], arm))
    rng.shuffle(jobs)
    candidate = _Candidate(SEED.instructions, BASE)

    def call(item):
        ev, c, arm = item
        return ev.score_one(candidate, c, digest(arm + candidate.encode()))[1]

    with ThreadPoolExecutor(max_workers=3) as pool:
        for idx in range(0, len(jobs), 6):
            recent = list(pool.map(call, jobs[idx : idx + 6]))
            if len(recent) >= 3 and all(r["status"] == "reader_failed" for r in recent):
                raise RuntimeError("Reader dispatch failed, inspect budget and receipts")
    for a, ids in arm_ids.items():
        trials = rows(OUT / "graded" / a / "trials.jsonl")
        g = {
            key(by_id[i]): next(
                (
                    r
                    for r in trials
                    if r["dataset"] == by_id[i].dataset and r["example"] == by_id[i].id
                ),
                {},
            )
            for i in ids
        }
        results[a] = objective(tuple(g), g) if ids else None
    campaign.write_json(OUT / ("partial-scores.json" if partial else "public-scores.json"), results)
    campaign.write_json(
        OUT / "reader-usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, phase)
    )


class Packet:
    def __init__(self, text):
        self.text, self.bytes_used, self.ids = text, len(text.encode()), ()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "gluo", "controls", "available", "evaluate"))
    stage = cli.parse_args().stage
    if stage in {"controls", "available", "evaluate"}:
        evaluate(controls_only=stage == "controls", partial=stage == "available")
    else:
        {"prepare": prepare, "gluo": gluo}[stage]()
