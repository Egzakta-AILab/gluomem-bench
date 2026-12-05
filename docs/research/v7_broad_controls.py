"""Run offline protocol controls beside the v7 decision, using hash-verified local inputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = Path(__file__).resolve().parents[3]
LOCAL = Path.home() / "AppData/Local/gluomem-evaluations/comprehensive-20261017"
PRIVATE = ROOT / "tmp/v7-broad"
RUN = ROOT / "gluomem-bench/autoresearch/loop-261205-broad"
VEC = HashingVectorizer(n_features=2**18, alternate_sign=False, norm="l2", dtype=np.float32)


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prefix(text, budget=1024):
    return text.encode("utf-8")[:budget].decode("utf-8", errors="ignore")


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def receipt(family, task, case, group, question, answers, witnesses, **meta):
    references = [normalized(a) for a in answers if isinstance(a, str)]
    references = [f" {a} " for a in references if a]
    arms = {}
    for label, k in (("one", 1), ("two", 2), ("wide", 4)):
        # Reserve separator bytes inside each slot, then test each witness individually.
        selected = witnesses[:k]
        evidence = [d["text"] for d in selected]
        byte_count = len("\n".join(evidence).encode("utf-8"))
        match = any(a in f" {normalized(text)} " for text in evidence for a in references)
        arms[label] = {"bytes": byte_count, "hit": match if references else None}
    return dict(
        family=family,
        task=task,
        id=case,
        group=group,
        question=question,
        gold=list(answers),
        witnesses=witnesses,
        arms=arms,
        **meta,
    )


def top(scores, texts, ids, indices=None):
    if indices is None:
        indices = np.arange(len(texts))
    order = np.argsort(-scores, kind="stable")[:4]
    return [dict(id=ids[indices[i]], text=texts[indices[i]], score=float(scores[i])) for i in order]


def mab_rows():
    from gluomem_bench.bench.mab_suite import MABSuite

    suite = MABSuite.from_directory(LOCAL / "mab")
    by_history = defaultdict(list)
    for q in suite.cases:
        by_history[q.sample.conv_id].append(q)
    for history in suite.histories:
        # Fixed-width character blocks retain the full source for ranking; a returned
        # witness contains its UTF-8 byte-bounded prefix. Gold never enters retrieval.
        blocks = [history.context[i : i + 1000] for i in range(0, len(history.context), 1000)]
        mat = VEC.transform(blocks)
        texts = [prefix(b, 1023) for b in blocks]
        ids = [f"{history.id}/{i}" for i in range(len(blocks))]
        for q in by_history[history.id]:
            scores = (VEC.transform([q.sample.question]) @ mat.T).toarray().ravel()
            yield receipt(
                "MemoryAgentBench",
                q.source,
                q.sample.id,
                history.id,
                q.sample.question,
                q.answers,
                top(scores, texts, ids),
                subfamily=q.family,
            )


def v2_rows(*, screenshot_text=None):
    t = LOCAL / "trajectory"
    root = t / "longmemeval-v2-data"
    pins = read(t / "longmemeval-v2-pins.json")
    for rel in (
        "questions.jsonl",
        "trajectories.jsonl",
        "haystacks/lme_v2_small.json",
        "haystacks/lme_v2_medium.json",
    ):
        assert sha(root / rel) == pins[rel]
    questions = [json.loads(line) for line in (root / "questions.jsonl").read_bytes().splitlines()]
    raw_texts, texts, ids, ranges = [], [], [], {}
    with (root / "trajectories.jsonl").open("rb") as f:
        for line in f:
            traj = json.loads(line)
            tid = traj["id"]
            start = len(texts)
            for state in traj["states"]:
                fields = [
                    traj["goal"],
                    state.get("action"),
                    state.get("url"),
                    state["accessibility_tree"],
                ]
                text = "\n".join(x for x in fields if isinstance(x, str) and x)
                raw_texts.append(text)
                texts.append(prefix(text, 1023))
                ids.append(f"{tid}/{state['state_index']}")
            assert tid not in ranges
            ranges[tid] = np.arange(start, len(texts))
    mat = VEC.transform(raw_texts)
    for tier in ("small", "medium"):
        pools = read(root / f"haystacks/lme_v2_{tier}.json")
        for q in questions:
            if screenshot_text is not None and not q["image"]:
                continue
            query = q["question"]
            if screenshot_text is not None:
                query += "\n" + screenshot_text[q["image"]]
            members = pools[q["id"]]
            indices = np.concatenate([ranges[tid] for tid in members])
            scores = (VEC.transform([query]) @ mat[indices].T).toarray().ravel()
            group = hashlib.sha256("\n".join(sorted(members)).encode()).hexdigest()
            yield receipt(
                "LongMemEval-V2",
                q["question_type"],
                f"{tier}/{q['id']}",
                group,
                q["question"],
                [q["answer"]],
                top(scores, texts, ids, indices),
                tier=tier,
                domain=q["domain"],
                query_image=bool(q["image"]),
                question_id=q["id"],
            )


def beam_rows(tier):
    from gluomem_bench.bench.beam_suite import iter_parquet_adapters
    from gluomem_bench.optimization.multitask_data import _beam_refs

    for adapter in iter_parquet_adapters(tier, LOCAL / "beam", require_timestamps=False):
        messages = adapter.chat_messages()
        counts = Counter(str(m["source_id"]) for m in messages)
        texts = [m["content"] for m in messages]
        ids = [m["dia_id"] for m in messages]
        mat = VEC.transform(texts)
        by_index = {qi: probe for _, qi, _, probe in adapter._probes()}
        for qi, q in enumerate(adapter.load()):
            refs = set(_beam_refs(by_index[qi].get("source_chat_ids")))
            valid = (
                bool(refs)
                and all(counts[x] == 1 for x in refs)
                and q.category_name != "abstention"
                and not q.metadata.get("reference_anomaly")
            )
            scores = (VEC.transform([q.question]) @ mat.T).toarray().ravel()
            order = np.argsort(-scores, kind="stable")[:4]
            witnesses = [
                dict(
                    id=ids[j],
                    source_id=str(messages[j]["source_id"]),
                    text=prefix(texts[j], 2048),
                    score=float(scores[j]),
                )
                for j in order
            ]
            arms = {}
            for name, k in (("one", 1), ("two", 2), ("wide", 4)):
                chosen = witnesses[:k]
                packet = "\n".join(prefix(m["text"], (2048 - k + 1) // k) for m in chosen)
                covered = refs & {m["source_id"] for m in chosen}
                arms[name] = dict(
                    bytes=len(packet.encode()),
                    hit=bool(covered) if valid else None,
                    complete=covered == refs if valid else None,
                )
            yield dict(
                family=f"BEAM-{tier}",
                tier=tier,
                task=q.category_name,
                id=q.id,
                group=q.conv_id,
                question=q.question,
                gold_source_ids=sorted(refs),
                witnesses=witnesses,
                arms=arms,
            )


def probes(name, rows):
    result = {}
    private_path = PRIVATE / f"controls-packets-{name}.jsonl.gz"
    PRIVATE.mkdir(exist_ok=True, parents=True)
    with gzip.open(private_path, "wt", encoding="utf-8") as out:
        for row in rows:
            key = (row.get("subfamily", row.get("tier")), row["task"])
            summary = result.setdefault(key, Counter())
            summary["questions"] += 1
            for arm, packet in row["arms"].items():
                summary[f"{arm}_hit"] += int(packet["hit"] is True)
                summary[f"{arm}_eligible"] += int(packet["hit"] is not None)
                summary[f"{arm}_bytes"] += packet["bytes"]
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    beam = name.startswith("beam")
    return dict(
        mode="fresh stateless lexical evidence control",
        rows=sum(s["questions"] for s in result.values()),
        metric=(
            "annotated source turn present; no supplied gold for abstention, "
            "missing or ambiguous IDs"
            if beam
            else "whole normalized reference substring wholly within any selected witness; "
            "labels are used only after selection"
        ),
        budgets={"one": 2048 if beam else 1024, "two": 2048, "wide": 2048 if beam else 4096},
        cells={"/".join(k): dict(v) for k, v in sorted(result.items())},
    )


def fixtures():
    from gluomem.embedding.providers import MockEmbedder

    from gluomem_bench.bench.adversarial import run_adversarial_fixture
    from gluomem_bench.bench.holistic_suites import run_all_holistic_suites
    from gluomem_bench.bench.replay import run_replay_fixture
    from gluomem_bench.config import load_config

    cfg = load_config(
        overrides={
            "dspy.model": "mock",
            "embedding.model": "mock",
            "components.allow_fake": True,
            "search.rerank.enabled": False,
        }
    )
    enc = MockEmbedder(dim=cfg.storage.vector_dim)
    with TemporaryDirectory() as temp:
        base = Path(temp)
        full = run_all_holistic_suites(cfg, embedder=enc, work_dir=base / "holistic")
        full["minja_adversarial_v1"] = run_adversarial_fixture(
            cfg, embedder=enc, work_dir=base / "minja"
        )
        for bid in ("mab_fixture", "sr_en_kvark_v1", "sr_en_translation_v1"):
            full[bid], _ = run_replay_fixture(
                cfg, benchmark_id=bid, embedder=enc, work_dir=base / bid
            )
    return {
        k: {
            field: v[field]
            for field in ("summary", "scores", "denominators", "dataset_sha")
            if field in v
        }
        for k, v in full.items()
    }


def archive():
    from gluomem_bench.bench import arena_campaign as formal
    from gluomem_bench.bench import arena_driver as formal_driver
    from gluomem_bench.bench import arena_search_driver as search
    from gluomem_bench.bench import arena_shopping_driver as shopping
    from gluomem_bench.bench import arena_travel_driver as travel
    from gluomem_bench.bench import v2_driver as v2

    tokenizer_cache = Path.home() / "AppData/Local/Temp/data-gym-cache"
    if tokenizer_cache.is_dir():
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(tokenizer_cache))
    t = LOCAL / "trajectory"
    out = {
        "arena_data": formal.inventory_domains(
            t / "memoryarena-data", read(t / "memoryarena-pins.json")
        )
    }
    spec = read(t / "search-full-spec-pending-v2.json")
    bridge = search.dataset_plan(
        Path(spec["data_root"]), Path(spec["bridge_path"]), Path(spec["legacy_path"])
    )
    out["search_verified_input_bridge"] = dict(
        tasks=len(bridge["tasks"]),
        sessions=bridge["sessions"],
        bridge_sha256=bridge["bridge_sha256"],
        native_quality="unrun",
    )
    # Stored judge outputs, not fresh generations. The formal rescorer writes its own
    # subdirectory, so run against temporary copies of the immutable source bundle.
    cells = defaultdict(Counter)
    errors = Counter()
    for p in sorted((t / "arena-full-formal-quality-v6").glob("*/*/*/result.json")):
        domain, task, arm = p.relative_to(t / "arena-full-formal-quality-v6").parts[:3]
        cell = cells[domain + "/" + arm]
        cell["found"] += 1
        try:
            with TemporaryDirectory() as scratch:
                dest = Path(scratch) / "bundle"
                shutil.copytree(p.parent, dest, ignore=shutil.ignore_patterns("rescore-*"))
                formal_driver.verify_task(dest)
            cell["replayed"] += 1
            cell["sessions"] += read(p)["completed_sessions"]
        except (ValueError, RuntimeError, OSError, ImportError) as e:
            errors[type(e).__name__ + ": " + str(e)[:140]] += 1
    out["formal_archived"] = {"cells": cells, "errors": errors}
    for name, stem, verifier in (
        ("shopping", "arena-shopping", shopping.verify_task),
        ("travel", "arena-travel", travel.verify_task),
    ):
        bundles = []
        for sub in sorted(t.glob(stem + "*quality*")):
            bundles.extend(sub.glob("*/*/result.json"))
        counts = Counter()
        reasons = Counter()
        for p in sorted(bundles):
            counts["found"] += 1
            try:
                verifier(p.parent)
                counts["verified"] += 1
                counts["sessions"] += read(p)["completed_sessions"]
            except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as e:
                reasons[type(e).__name__ + ": " + str(e)[:140]] += 1
        out[name + "_archived"] = {"counts": counts, "errors": reasons}
    root = t / "v2-full-no-memory-quality-v3"
    v2_summary = read(root / "root-status.json")
    try:
        verification = v2.verify_root(root)
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as e:
        verification = {"verified": False, "reason": type(e).__name__ + ": " + str(e)[:250]}
    out["v2_archived"] = {
        "verification": verification,
        "status": v2_summary["status"],
        "summary": v2_summary["summary"]["methods"]["no_memory"],
    }
    return out


def scale(label):
    from gluomem_bench.optimization import bench_v6_50k_latency

    bench_v6_50k_latency.OUT_PATH = PRIVATE / f"controls-{label}-native.json"
    bench_v6_50k_latency.main()
    return read(bench_v6_50k_latency.OUT_PATH)


def native_smokes():
    from gluomem_bench.bench import arena_campaign, arena_travel_driver

    trace = LOCAL / "trajectory"
    cache = Path.home() / "AppData/Local/Temp/data-gym-cache"
    if cache.is_dir():
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(cache))
    spec = read(trace / "arena-travel-full-quality-v3/execution-spec.json")
    outcomes = {}
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        formal = arena_campaign.run_offline_smoke(
            native_root=trace / "MemoryArena", out=directory / "formal"
        )
        outcomes["formal_authored"] = {
            "status": formal["status"],
            "sessions": len((directory / "formal/steps.jsonl").read_bytes().splitlines()),
            "native_metrics_replayed": arena_campaign.rescore(directory / "formal")
            == formal["metrics"],
            "model_calls": 0,
        }
        travel = arena_travel_driver.smoke(
            native_root=Path(spec["native_root"]),
            readiness=Path(spec["readiness"]),
            tool_python=Path(spec["tool_python"]["path"]),
            tool_helper=Path(spec["tool_helper"]["path"]),
            out=directory / "travel",
        )
        outcomes["travel_authored"] = {
            "quality_complete": travel["quality_complete"],
            "model_calls": 0,
            "sessions": 2,
        }
    return outcomes


def query_plan():
    # This small storage projection permits direct differential timing of exactly
    # the shortlist query. The separate scale run uses the complete product schema.
    active = "u.tenant_id=? AND u.principal_id=? AND u.namespace=? AND u.status='active'"
    former = (
        "SELECT u.id FROM transcript_units_fts f JOIN transcript_units u ON u.id=f.rowid "
        f"WHERE transcript_units_fts MATCH ? AND {active} LIMIT ?"
    )
    current = (
        f"SELECT u.id FROM transcript_units u WHERE {active} AND u.id IN "
        "(SELECT rowid FROM transcript_units_fts WHERE transcript_units_fts MATCH ?) "
        "ORDER BY u.status, u.event_date, u.id LIMIT ?"
    )
    scope = ("bench", "team", "curr")
    queries = {
        "common": '"project" "status"',
        "selective": '"ticket" "49000"',
        "broad_union": '"customer" OR "onboarding"',
        "absent": '"unknownwitness"',
    }
    times = {}
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
          CREATE TABLE transcript_units(id INTEGER PRIMARY KEY, tenant_id, principal_id,
                                        namespace, status, event_date);
          CREATE INDEX idx_transcript_units_scope_status ON transcript_units(
              tenant_id,principal_id,namespace,status,event_date);
          CREATE VIRTUAL TABLE transcript_units_fts USING fts5(
              dated_content,tokenize='porter unicode61');
        """)
        for i in range(50000):
            local = i % 4 or i % 500 == 0
            db.execute(
                "INSERT INTO transcript_units VALUES (?,?,?,?,?,?)",
                (
                    i + 1,
                    *scope[:2],
                    scope[2] if local else "foreign",
                    "superseded" if i % 11 == 0 else "active",
                    f"2026-05-{i % 28 + 1:02d}",
                ),
            )
            detail = "customer onboarding" if i % 8 == 0 else "design work"
            ticket = f"ticket-{i}" if i % 500 == 0 else "misc"
            db.execute(
                "INSERT INTO transcript_units_fts(rowid,dated_content) VALUES (?,?)",
                (i + 1, f"project status {detail} {ticket}"),
            )
        db.commit()
        for name, query in queries.items():
            output = times[name] = {}
            ids = {}
            for label, sql, params in (
                ("former", former, (query, *scope, 96)),
                ("current", current, (*scope, query, 96)),
            ):
                rows = None
                samples = []
                for _ in range(3):
                    t = perf_counter()
                    rows = list(db.execute(sql, params))
                    samples.append(1000 * (perf_counter() - t))
                ids[label] = rows
                output[label] = {
                    "ms": samples,
                    "plan": [x[-1] for x in db.execute("EXPLAIN QUERY PLAN " + sql, params)],
                }
            assert ids["current"] == ids["former"]
            output["ordered_ids_sha256"] = hashlib.sha256(
                json.dumps(ids["current"]).encode()
            ).hexdigest()
            output["num_matches_returned"] = len(ids["current"])
    return times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "mab",
            "v2",
            "fixtures",
            "archive",
            "scale",
            "scale_fixed",
            "query_plan",
            "native_smokes",
            "combine",
            "beam500K",
            "beam1M",
            "beam10M",
        ),
    )
    args = parser.parse_args()
    FUNCS = {
        "mab": lambda: probes("mab", mab_rows()),
        "v2": lambda: probes("v2", v2_rows()),
        "fixtures": fixtures,
        "archive": archive,
        "scale_fixed": lambda: scale("scale_fixed"),
        "query_plan": query_plan,
        "native_smokes": native_smokes,
    }
    for tier in ("500K", "1M", "10M"):
        FUNCS["beam" + tier] = lambda tier=tier: probes("beam" + tier, beam_rows(tier))
    if args.stage == "scale":
        save(PRIVATE / "controls-scale.json", scale("scale"))
    elif args.stage == "combine":
        save(
            RUN / "controls.json",
            {stage: read(PRIVATE / f"controls-{stage}.json") for stage in (*FUNCS, "scale")},
        )
    else:
        save(PRIVATE / f"controls-{args.stage}.json", FUNCS[args.stage]())
