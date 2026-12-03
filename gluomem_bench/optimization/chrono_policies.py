"""Train bounded chronology policies against a shared outcome evaluator."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path
from statistics import fmean

from . import campaign, metering, scaled_ada
from .multitask_optimizers import _QuietLogger

SPACE = {
    "write": ("incumbent", "raw", "review"),
    "retrieval": ("incumbent", "char", "word", "hybrid_char"),
    "reader": ("seed", "chronology", "scope", "verification"),
}
BASE = {field: options[0] for field, options in SPACE.items()}
READ_INSTRUCTIONS = {
    "seed": (
        "Use the supplied memory to answer the request accurately. "
        "Respect the requested response format."
    ),
    "chronology": (
        "Use the state supported at the requested time, or the latest supported state when no "
        "time is specified. An applicable correction replaces only what it changes. A withdrawal "
        "leaves the affected fact unknown unless there is a later applicable statement. "
        "Consider each requested field independently. Follow the requested output format."
    ),
    "scope": (
        "Match each requested field to records referring directly to the requested person, "
        "entity, audience, project, or occasion. Use temporal language to decide which of those "
        "records applies. Read related records to resolve partial updates, and use null for a "
        "field without applicable evidence. Follow the requested output format."
    ),
    "verification": (
        "Check each answer against an applicable source record and distinguish fact from guess, "
        "conditional intent, example, and quote. Where a later record explicitly revises a field, "
        "use the revision and retain any unrelated, still applicable values. Use null when a "
        "needed fact is missing or withdrawn. Follow the requested output format."
    ),
}
POLICY_NOTES = {
    "write": {
        "incumbent": "SDK ingest with the frozen extractor and ordinary lifecycle rules",
        "raw": "SDK ingest with raw text and no extracted records",
        "review": "SDK ingest with extracted records requiring review",
    },
    "retrieval": {
        "incumbent": "SDK recall and verified source evidence",
        "char": "Scoped active frames and sources, character relevance, density packing",
        "word": "Active sources, word relevance, rank packing",
        "hybrid_char": "SDK hybrid shortlist followed by character relevance",
    },
    "reader": READ_INSTRUCTIONS,
}


class _AggregateLedger:
    """Use a measured aggregate-only input envelope with canonical receipt settling."""

    def __init__(self, ledger, hold):
        self.ledger = ledger
        self.run = ledger.run
        self.hold = hold

    def reserve(self, role, model, digest, _hold):
        if role != "teacher" or model != campaign.TEACHER:
            raise ValueError("Unexpected reflection route")
        return self.ledger.reserve(role, model, digest, self.hold)

    def connect(self):
        return self.ledger.connect()

    def settle(self, *args, **kwargs):
        return self.ledger.settle(*args, **kwargs)


def policy_key(policy):
    return json.dumps(policy, sort_keys=True, allow_nan=False)


def enumerate_policies(space):
    fields = tuple(space)
    return [dict(zip(fields, values, strict=True)) for values in itertools.product(*space.values())]


def gepa_search(base, space, evaluate, reflect, *, attempts, seed):
    """Use GEPA's per-stratum frontier and an aggregate-only proposer."""
    from gepa import optimize
    from gepa.core.adapter import EvaluationBatch

    reports = {}
    proposals = []
    fatal = None

    def measure(policy):
        key = policy_key(policy)
        if key not in reports:
            reports[key] = evaluate(policy)
        return reports[key]

    initial = measure(base)
    cells = [(row["dataset"], row["task"]) for row in initial["strata"]]
    options = enumerate_policies(space)

    class Adapter:
        propose_new_texts = None

        def evaluate(self, batch, candidate, capture_traces=False):
            report = measure(json.loads(candidate["policy"]))
            by_cell = {(row["dataset"], row["task"]): row for row in report["strata"]}
            rows = [by_cell[cell] for cell in batch]
            return EvaluationBatch(
                rows, [row["fitness"] for row in rows], rows if capture_traces else None
            )

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {"policy": eval_batch.trajectories}

    def propose(candidate, reflective_dataset, components_to_update):
        nonlocal fatal
        if fatal or len(proposals) >= attempts - 1:
            return {}
        parent = json.loads(candidate["policy"])
        try:
            revision = reflect(parent, reflective_dataset["policy"], tuple(reports))
        except Exception as error:
            fatal = error
            return {}
        if revision in options and policy_key(revision) not in reports:
            proposals.append({"parent": parent, "candidate": revision, "operator": "reflection"})
        else:
            remaining = [option for option in options if policy_key(option) not in reports]
            revision = min(remaining, key=lambda option: sum(option[k] != parent[k] for k in space))
            proposals.append(
                {"parent": parent, "candidate": revision, "operator": "local fallback"}
            )
        return {"policy": policy_key(revision)}

    result = optimize(
        seed_candidate={"policy": policy_key(base)},
        trainset=cells,
        valset=cells,
        adapter=Adapter(),
        custom_candidate_proposer=propose,
        candidate_selection_strategy="pareto",
        frontier_type="instance",
        reflection_minibatch_size=len(cells),
        max_metric_calls=len(cells) * (1 + 3 * attempts),
        stop_callbacks=lambda state: fatal is not None or len(proposals) >= attempts - 1,
        skip_perfect_score=False,
        track_best_outputs=False,
        logger=_QuietLogger(),
        use_merge=False,
        seed=seed,
    )
    if fatal is not None:
        raise fatal
    evaluations = [{"policy": json.loads(key), **report} for key, report in reports.items()]
    return {
        "winner": max(evaluations, key=lambda row: row["fitness"])["policy"],
        "gepa_version": metadata.version("gepa"),
        "metric_calls": result.total_metric_calls,
        "admitted": [json.loads(candidate["policy"]) for candidate in result.candidates],
        "proposals": proposals,
        "evaluations": evaluations,
    }


def random_search(base, space, evaluate, *, attempts, seed):
    pool = [policy for policy in enumerate_policies(space) if policy != base]
    policies = [base, *random.Random(seed).sample(pool, attempts - 1)]
    rows = [{"policy": policy, **evaluate(policy)} for policy in policies]
    return {
        "winner": max(rows, key=lambda row: row["fitness"])["policy"],
        "seed": seed,
        "evaluations": rows,
    }


def adaevolve_search(base, space, evaluate, *, attempts, seed):
    return scaled_ada.search(base, space, evaluate, attempts=attempts, seed=seed)


def _reflector(ledger, credential):
    failures = []

    def propose(parent, feedback, measured):
        if failures:
            return None
        aggregate = [
            {
                "stratum": index,
                "success_rate": row["fitness"],
                "count": row["count"],
                "empty_packets": row["empty_packets"],
                "stale_answers": row["stale_answers"],
            }
            for index, row in enumerate(feedback)
        ]
        payload = {
            "options": POLICY_NOTES,
            "parent": parent,
            "training": aggregate,
            "already_measured": [json.loads(key) for key in measured],
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "Reflect on aggregate chronological memory action scores and choose one unseen "
                    "combination to improve exact completion. Use the three policy option keys. "
                    "Output a complete bare JSON object with write, retrieval, reader keys only."
                ),
            },
            {"role": "user", "content": policy_key(payload)},
        ]
        size = len(policy_key(messages).encode())
        if size > 16_384:
            raise ValueError("Aggregate reflection exceeded its fixed message envelope")
        output_limit = 512
        hold = campaign.TEACHER_RATES.charge(size * 8 + 8192, output_limit)
        teacher = metering.MeteredModel(
            role="teacher",
            key=credential,
            model=campaign.TEACHER,
            rates=campaign.TEACHER_RATES,
            client=metering.post_json,
            ledger=_AggregateLedger(ledger, hold),
        )
        try:
            with metering.trace_scope("chrono.search.gepa.reflect", candidate=policy_key(parent)):
                answer = teacher(messages, max_output_tokens=output_limit)
        except (ValueError, RuntimeError, OSError) as error:
            failures.append(type(error).__name__)
            print(f"Aggregate reflection unavailable ({failures[-1]}).", flush=True)
            return None
        try:
            return json.loads(answer.strip().removeprefix("```json").removesuffix("```").strip())
        except ValueError:
            return None

    return propose, failures


def _panel(histories, count, seed):
    groups = defaultdict(list)
    by_task = defaultdict(list)
    rng = random.Random(seed)
    for history in histories:
        for step in history["steps"]:
            if step["op"] == "ask":
                groups[history["id"]].append(step)
                by_task[step["task"]].append(step)
    for bucket in itertools.chain(groups.values(), by_task.values()):
        rng.shuffle(bucket)
    chosen = {}
    for bucket in groups.values():
        step = min(bucket, key=lambda step: sum(s["task"] == step["task"] for s in chosen.values()))
        chosen[step["id"]] = step
    while len(chosen) < min(count, sum(map(len, groups.values()))):
        candidates = sorted(
            by_task, key=lambda task: sum(s["task"] == task for s in chosen.values())
        )
        for task in candidates:
            if step := next((q for q in by_task[task] if q["id"] not in chosen), None):
                chosen[step["id"]] = step
                break
    return chosen


def _packets(histories, selected, policies, *, mode="fake", meter=None, telemetry=None):
    from .chrono_gluo import GluoHistory, build_runtime, pack_evidence

    cfg, embedder, extractors = build_runtime(mode=mode, meter=meter)
    groups = defaultdict(list)
    for policy in policies:
        groups[policy["write"]].append(policy["retrieval"])
    output = defaultdict(dict)
    with tempfile.TemporaryDirectory(prefix="chrono-search-") as td:
        for write, reads in groups.items():
            for history in histories:
                path = Path(td) / write / (history["id"] + ".mind")
                path.parent.mkdir(parents=True, exist_ok=True)
                with GluoHistory(
                    path, cfg, embedder, extractors, history_id=history["id"]
                ) as memory:
                    for step in history["steps"]:
                        if step["op"] != "ask":
                            start = time.perf_counter()
                            with metering.trace_scope(
                                "chrono.search.write", case_id=history["id"], candidate=write
                            ):
                                receipt = memory.apply(step, write_policy=write)
                            if telemetry is not None:
                                telemetry.append(
                                    {
                                        "write_policy": write,
                                        "history": history["id"],
                                        "op": step["op"],
                                        "source": step["source"],
                                        "latency_ms": (time.perf_counter() - start) * 1000,
                                        "receipt": receipt,
                                    }
                                )
                        elif step["id"] in selected:
                            for retrieval in dict.fromkeys(reads):
                                start = time.perf_counter()
                                items = memory.retrieve(step, retrieval_policy=retrieval)
                                text = pack_evidence(items)
                                output[(write, retrieval)][step["id"]] = {
                                    "id": step["id"],
                                    "text": text,
                                    "latency_ms": (time.perf_counter() - start) * 1000,
                                    "status": "ok" if items else "empty",
                                }
                if telemetry is not None:
                    telemetry.append(
                        {
                            "write_policy": write,
                            "history": history["id"],
                            "storage_bytes": sum(
                                f.stat().st_size for f in path.parent.glob(path.name + "*")
                            ),
                        }
                    )
    return output


def _student(ledger):
    return metering.MeteredModel(
        role="student",
        key=os.environ["OPENROUTER_API_KEY"],
        model=metering.STUDENT,
        rates=campaign.STUDENT_RATES,
        client=metering.post_json,
        ledger=ledger,
    )


def _memoized_writer(student):
    responses = {}

    def write(messages, *, max_output_tokens):
        key = policy_key([messages, max_output_tokens])
        if key not in responses:
            responses[key] = student(messages, max_output_tokens=max_output_tokens)
        return responses[key]

    return write


def train(data, out, *, attempts, seed, train_questions, run, no_teacher=False, mode="live"):
    from .chrono_actions import grade, messages

    histories = json.loads((data / "train.json").read_text(encoding="utf-8"))["histories"]
    gold = json.loads((data / "train-gold.json").read_text(encoding="utf-8"))
    selected = _panel(histories, train_questions, seed)
    manifest = {
        "attempts": attempts,
        "seed": seed,
        "selected_training_ids": list(selected),
        "sha256": {
            name: hashlib.sha256((data / name).read_bytes()).hexdigest()
            for name in ("train.json", "train-gold.json")
        },
        "space": POLICY_NOTES,
        "run": run,
        "cap_usd": 2,
        "reflection": not no_teacher,
        "write_runtime": mode,
        "write_model": metering.STUDENT if mode == "live" else None,
        "embedding": (
            "sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        ),
        "code": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("chrono_policies.py", "chrono_gluo.py", "chrono_actions.py")
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    if (out / "training-manifest.json").exists():
        raise FileExistsError("Training directory was already used")
    campaign.write_json(out / "training-manifest.json", manifest)
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER,
        run,
        metering.micros(2),
        hashlib.sha256(policy_key(manifest).encode()).hexdigest(),
    )
    student = _student(ledger)
    writer = _memoized_writer(student) if mode == "live" else None
    reflect, reflection_failures = (
        _reflector(ledger, os.environ["OPENAI_API_KEY"])
        if not no_teacher
        else ((lambda _parent, _feedback, _measured: None), [])
    )
    packet_cache = {}
    answer_cache = {}
    reports = {}
    writes = []
    with ThreadPoolExecutor(max_workers=3) as workers:

        def evaluate(policy):
            key = policy_key(policy)
            if key in reports:
                return reports[key]
            packet_key = (policy["write"], policy["retrieval"])
            if packet_key not in packet_cache:
                related = [
                    p
                    for p in enumerate_policies(SPACE)
                    if p["write"] == policy["write"] and p["reader"] == "seed"
                ]
                packet_cache.update(
                    _packets(
                        histories, selected, related, mode=mode, meter=writer, telemetry=writes
                    )
                )
                campaign.write_json(out / "training-writes.json", writes)
            packets = packet_cache[packet_key]
            instructions = READ_INSTRUCTIONS[policy["reader"]]

            def read(case):
                step = selected[case]
                row = packets[case]
                cache_key = (case, row["text"], instructions)
                if cache_key not in answer_cache:
                    try:
                        with metering.trace_scope(
                            "chrono.search.train", case_id=case, candidate=key
                        ):
                            answer = student(
                                messages(step["query"], row["text"], instructions),
                                max_output_tokens=192,
                            )
                    except ValueError as error:
                        if not str(error).startswith("Incomplete student response; usage charged"):
                            raise
                        answer = ""
                    graded = grade(answer, gold[case])
                    answer_cache[cache_key] = {
                        "success": bool(graded["success"]),
                        "stale": bool(graded["stale_or_withdrawn_output"]),
                    }
                return {
                    "id": case,
                    "task": step["task"],
                    "empty": row["status"] == "empty",
                    **answer_cache[cache_key],
                }

            rows = list(workers.map(read, selected))
            tasks = sorted({row["task"] for row in rows})
            strata = []
            for task in tasks:
                members = [row for row in rows if row["task"] == task]
                strata.append(
                    {
                        "dataset": "chrono",
                        "task": task,
                        "fitness": fmean(r["success"] for r in members),
                        "count": len(members),
                        "empty_packets": sum(r["empty"] for r in members),
                        "stale_answers": sum(r["stale"] for r in members),
                    }
                )
            report = {"fitness": fmean(r["success"] for r in rows), "strata": strata}
            reports[key] = report
            with (out / "training-evaluations.jsonl").open("a", encoding="utf-8") as f:
                f.write(policy_key({"policy": policy, "outcomes": rows, **report}) + "\n")
            print(
                f"training candidate {len(reports)}: {key} -> {report['fitness']:.3f}", flush=True
            )
            return report

        results = {}
        for name, search in (
            ("gepa", gepa_search),
            ("ada", adaevolve_search),
            ("random", random_search),
        ):
            args = (BASE, SPACE, evaluate, reflect) if name == "gepa" else (BASE, SPACE, evaluate)
            results[name] = search(*args, attempts=attempts, seed=seed)
            campaign.write_json(out / f"{name}.json", results[name])
    counts = {name: len(result["evaluations"]) for name, result in results.items()}
    if any(count != attempts for count in counts.values()):
        raise RuntimeError(f"Candidate counts differ from the matched design: {counts}")
    campaign.write_json(
        out / "freeze.json",
        {
            "arms": {name: result["winner"] for name, result in results.items()},
            "instructions": READ_INSTRUCTIONS,
            "counts": counts,
            "reflection_failures": reflection_failures,
            "manifest": manifest,
            "meter": campaign.budget_report(campaign.DEFAULT_LEDGER, run),
        },
    )


def emit_holdout(data, out, *, run=None, cap_usd=None, incumbent_packets=None):
    frozen = json.loads((out / "freeze.json").read_text(encoding="utf-8"))
    for name, digest in frozen["manifest"]["code"].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Frozen code changed: {name}")
    histories = json.loads((data / "holdout.json").read_text(encoding="utf-8"))["histories"]
    asks = {step["id"] for history in histories for step in history["steps"] if step["op"] == "ask"}
    mode = frozen["manifest"]["write_runtime"]
    replay = list(frozen["arms"].values())
    packets = {}
    if incumbent_packets is not None and mode == "live":
        names = {
            "incumbent": "gluo_base",
            "char": "gluo_char",
            "word": "gluo_word",
            "hybrid_char": "gluo_hybrid_char",
        }
        with incumbent_packets.open(encoding="utf-8") as f:
            incumbent_rows = list(map(json.loads, f))
        for policy in frozen["arms"].values():
            if policy["write"] != "incumbent":
                continue
            retrieval = policy["retrieval"]
            rows = {row["id"]: row for row in incumbent_rows if row["arm"] == names[retrieval]}
            if set(rows) == asks:
                packets[("incumbent", retrieval)] = rows
                replay.remove(policy)
    writer = None
    if mode == "live" and any(policy["write"] != "raw" for policy in replay):
        if not run or not cap_usd:
            raise ValueError("Holdout DSPy writing requires its separately metered allowance")
        ledger = metering.Ledger(
            campaign.DEFAULT_LEDGER,
            run,
            metering.micros(cap_usd),
            hashlib.sha256(policy_key(frozen).encode()).hexdigest(),
        )
        writer = _memoized_writer(_student(ledger))
    else:
        mode = "fake"
    writes = []
    if replay:
        packets.update(_packets(histories, asks, replay, mode=mode, meter=writer, telemetry=writes))
    campaign.write_json(out / "holdout-writes.json", writes)
    if incumbent_packets is not None:
        campaign.write_json(
            out / "holdout-shared-packets.json",
            {
                "input_sha256": hashlib.sha256(incumbent_packets.read_bytes()).hexdigest(),
                "input": incumbent_packets.name,
                "replayed_arms": [
                    name for name, policy in frozen["arms"].items() if policy in replay
                ],
            },
        )
    if writer is not None:
        campaign.write_json(
            out / "holdout-write-meter.json", campaign.budget_report(campaign.DEFAULT_LEDGER, run)
        )
    with (out / "packets-holdout.jsonl").open("x", encoding="utf-8") as f:
        for name, policy in frozen["arms"].items():
            for row in packets[(policy["write"], policy["retrieval"])].values():
                f.write(
                    policy_key(
                        {
                            **row,
                            "arm": name,
                            "instructions": frozen["instructions"][policy["reader"]],
                        }
                    )
                    + "\n"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "holdout"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--seed", type=int, default=261203)
    parser.add_argument("--train-questions", type=int, default=30)
    parser.add_argument("--run")
    parser.add_argument("--holdout-writer-cap", type=float)
    parser.add_argument("--incumbent-packets", type=Path)
    parser.add_argument("--writer", choices=("live", "fake"), default="live")
    parser.add_argument("--no-teacher", action="store_true")
    args = parser.parse_args()
    out = args.data / "search"
    if args.stage == "train":
        train(
            args.data,
            out,
            attempts=args.attempts,
            seed=args.seed,
            train_questions=args.train_questions,
            run=args.run or "dec03-chrono-policy-train",
            no_teacher=args.no_teacher,
            mode=args.writer,
        )
    else:
        emit_holdout(
            args.data,
            out,
            run=args.run,
            cap_usd=args.holdout_writer_cap,
            incumbent_packets=args.incumbent_packets,
        )


if __name__ == "__main__":
    main()
