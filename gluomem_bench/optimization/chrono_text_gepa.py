"""Reflect on live writer and reader instructions on a fixed training-only cohort."""

import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib import metadata
from pathlib import Path
from statistics import fmean

from . import campaign, metering
from .chrono_actions import grade, messages
from .chrono_gluo import GluoHistory, build_runtime, pack_evidence
from .chrono_policies import READ_INSTRUCTIONS, _AggregateLedger, _student, policy_key
from .multitask_optimizers import _QuietLogger

TASKS = {"extraction": "event_claims", "conflict": "consolidate"}
READ = READ_INSTRUCTIONS["seed"]
SEED = 261203
CAP = 1.10
PROPOSALS = 2


def instructions(extractors, additions):
    """Change the active predictors on one research extractor instance."""
    original = {}
    for field, task in TASKS.items():
        extractors._module(task)
        predictors = tuple(extractors._modules[task].predictors())
        (predictor,) = predictors
        previous = predictor.signature.instructions
        original[field] = previous
        amendment = additions[field]
        if amendment:
            predictor.signature = predictor.signature.with_instructions(
                previous + "\n\n" + amendment
            )
    return {**original, "reader": READ}


def reflect(ledger, original, parent, feedback, attempted):
    payload = {
        "current_generic_instructions": original,
        "current_additions": parent,
        "previous_additions": attempted,
        "aggregate_training": feedback,
    }
    prompts = [
        {
            "role": "system",
            "content": (
                "Amend three generic chronological memory instructions for better exact actions. "
                "Suggest one new set of short instructions for extraction/retention, conflict "
                "resolution and reading. Distinguish correction from parallel scoped rules, and "
                "preserve still-applicable independent facts. Amend existing instructions without "
                "changing the input/output schema or naming any workflow, entity, test, key, or "
                "external service. Return only a JSON object with extraction, conflict and reader "
                "string values. Each addition must be 40–310 characters."
            ),
        },
        {"role": "user", "content": policy_key(payload)},
    ]
    size = len(policy_key(prompts).encode())
    if size > 16_384:
        raise ValueError("Aggregate teacher envelope exceeded")
    output = 768
    teacher = metering.MeteredModel(
        role="teacher",
        key=os.environ["OPENAI_API_KEY"],
        model=campaign.TEACHER,
        rates=campaign.TEACHER_RATES,
        client=metering.post_json,
        ledger=_AggregateLedger(ledger, campaign.TEACHER_RATES.charge(size * 8 + 8192, output)),
    )
    with metering.trace_scope("chrono.text_gepa.reflect", candidate=policy_key(parent)):
        answer = teacher(prompts, max_output_tokens=output)
    try:
        revision = json.loads(answer.strip().removeprefix("```json").removesuffix("```").strip())
    except ValueError:
        return None
    if not isinstance(revision, dict) or revision.keys() != parent.keys() or revision in attempted:
        return None
    if not all(
        type(text) is str
        and 40 <= len(text) <= 310
        and text.isprintable()
        and "http" not in text.casefold()
        for text in revision.values()
    ):
        return None
    return revision


def outcome_cost(ledger, candidate):
    sha = hashlib.sha256(candidate.encode()).hexdigest()
    with closing(ledger.connect()) as db:
        rows = db.execute(
            """SELECT stage, COUNT(*), COALESCE(SUM(actual),0), COALESCE(SUM(
                CASE WHEN actual IS NULL THEN held ELSE 0 END),0)
                FROM optimization_usage JOIN calls USING(id) WHERE run=? AND candidate_hash=?
                AND stage IN ('chrono.text_gepa.write', 'chrono.text_gepa.read') GROUP BY stage""",
            (ledger.run, sha),
        ).fetchall()
    return {
        stage: {"requests": count, "accounted_micros": actual, "pending_micros": pending}
        for stage, count, actual, pending in rows
    }


def execute(candidate, histories, gold, ledger):
    key = policy_key(candidate)
    student = _student(ledger)
    seen_prompts = {field: 0 for field in TASKS}

    def writer(prompt, *, max_output_tokens):
        for field in TASKS:
            if candidate[field] and any(candidate[field] in row["content"] for row in prompt):
                seen_prompts[field] += 1
        return student(prompt, max_output_tokens=max_output_tokens)

    cfg, embedder, extractors = build_runtime("live", meter=writer)
    original = instructions(extractors, candidate)
    packet_rows = []
    with tempfile.TemporaryDirectory(prefix="chrono-text-gepa-") as store:
        for history in histories:
            history_id = history["id"]
            with GluoHistory(
                Path(store) / (history_id + ".mind"),
                cfg,
                embedder,
                extractors,
                history_id=history_id,
            ) as memory:
                for step in history["steps"]:
                    if step["op"] != "ask":
                        with metering.trace_scope(
                            "chrono.text_gepa.write", case_id=history_id, candidate=key
                        ):
                            memory.apply(step)
                    else:
                        packet_rows.append((step, pack_evidence(memory.retrieve(step))))

    def read(row):
        step, packet = row
        case = step["id"]
        prompt = messages(
            step["query"],
            packet,
            READ + ("\n\n" + candidate["reader"] if candidate["reader"] else ""),
        )
        with metering.trace_scope("chrono.text_gepa.read", case_id=case, candidate=key):
            answer = student(prompt, max_output_tokens=192)
        return {"id": case, "task": step["task"], "empty": not packet, **grade(answer, gold[case])}

    with ThreadPoolExecutor(max_workers=3) as workers:
        rows = list(workers.map(read, packet_rows))
    groups = {
        task: [row for row in rows if row["task"] == task]
        for task in sorted({r["task"] for r in rows})
    }
    aggregate = [
        {
            "task": task,
            "count": len(group),
            "accuracy": fmean(row["success"] for row in group),
            "stale_outputs": sum(row["stale_or_withdrawn_output"] for row in group),
            "empty_packets": sum(row["empty"] for row in group),
        }
        for task, group in groups.items()
    ]
    return original, {
        "rows": rows,
        "aggregate": aggregate,
        "prompt_hits": seen_prompts,
        "cost": outcome_cost(ledger, key),
    }


def optimize(data, out, run):
    from gepa import optimize as gepa_optimize
    from gepa.core.adapter import EvaluationBatch

    train_file = data / "train.json"
    gold_file = data / "train-gold.json"
    histories = json.loads(train_file.read_text(encoding="utf-8"))["histories"]
    histories = sorted(
        histories, key=lambda h: hashlib.sha256(f"chrono-text-gepa-v1::{h['id']}".encode()).digest()
    )[:3]
    gold = json.loads(gold_file.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "run": run,
        "cap_usd": CAP,
        "proposals": PROPOSALS,
        "train_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest(),
        "gold_sha256": hashlib.sha256(gold_file.read_bytes()).hexdigest(),
        "history_ids": [history["id"] for history in histories],
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "acceptance": {
            "increase_action_success": True,
            "no_new_stale_ids": True,
            "max_cost_multiple": 1.10,
            "require_two_live_writer_prompt_hits": True,
        },
    }
    campaign.write_json(out / "manifest.json", manifest)
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER,
        run,
        metering.micros(CAP),
        hashlib.sha256(policy_key(manifest).encode()).hexdigest(),
    )
    base = {field: "" for field in (*TASKS, "reader")}
    reports = {}
    attempted = []
    original = None
    fatal = None

    def measure(additions):
        nonlocal original
        key = policy_key(additions)
        if key not in reports:
            original, report = execute(additions, histories, gold, ledger)
            reports[key] = report
            with (out / "evaluations.jsonl").open("a", encoding="utf-8") as f:
                f.write(policy_key({"additions": additions, **report}) + "\n")
            successes = sum(r["success"] for r in report["rows"])
            print(
                f"Instruction evaluation {len(reports)}: {successes}/{len(report['rows'])}",
                flush=True,
            )
        return reports[key]

    seed_report = measure(base)
    tasks = [row["task"] for row in seed_report["aggregate"]]

    class Adapter:
        propose_new_texts = None

        def evaluate(self, batch, candidate, capture_traces=False):
            report = measure({field: candidate[field] for field in base})
            rows = {row["task"]: row for row in report["aggregate"]}
            matched = [rows[task] for task in batch]
            return EvaluationBatch(
                matched, [row["accuracy"] for row in matched], matched if capture_traces else None
            )

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {"aggregate": eval_batch.trajectories}

    def propose(candidate, reflective, components):
        nonlocal fatal
        if len(attempted) >= PROPOSALS or fatal is not None:
            return {}
        try:
            revision = reflect(ledger, original, candidate, reflective["aggregate"], attempted)
        except Exception as error:
            fatal = error
            return {}
        attempted.append(revision)
        campaign.write_json(out / "proposals.json", attempted)
        return revision or {}

    result = gepa_optimize(
        seed_candidate=base,
        trainset=tasks,
        valset=tasks,
        adapter=Adapter(),
        custom_candidate_proposer=propose,
        candidate_selection_strategy="pareto",
        reflection_minibatch_size=len(tasks),
        max_metric_calls=len(tasks) * 10,
        stop_callbacks=lambda state: len(attempted) >= PROPOSALS or fatal is not None,
        skip_perfect_score=False,
        use_merge=False,
        logger=_QuietLogger(),
        seed=SEED,
    )
    if fatal is not None:
        raise fatal

    def metrics(report):
        outcomes = report["rows"]
        return {
            "successes": sum(r["success"] for r in outcomes),
            "total": len(outcomes),
            "stale_ids": [r["id"] for r in outcomes if r["stale_or_withdrawn_output"]],
            "cost_micros": sum(s["accounted_micros"] for s in report["cost"].values()),
            "pending_micros": sum(s["pending_micros"] for s in report["cost"].values()),
            "writer_prompt_hits": report["prompt_hits"],
        }

    baseline = metrics(seed_report)
    candidates = []
    for key, report in reports.items():
        if key == policy_key(base):
            continue
        row = metrics(report)
        checks = {
            "more_exact_actions": row["successes"] > baseline["successes"],
            "no_new_stale": set(row["stale_ids"]) <= set(baseline["stale_ids"]),
            "cost_within_ten_percent": (
                row["pending_micros"] == baseline["pending_micros"] == 0
                and row["cost_micros"] * 100 <= baseline["cost_micros"] * 110
            ),
            "both_writer_instructions_observed": all(row["writer_prompt_hits"].values()),
        }
        candidates.append(
            {"additions": json.loads(key), **row, "gate": checks, "eligible": all(checks.values())}
        )
    winner = max(
        (row for row in candidates if row["eligible"]),
        key=lambda row: (row["successes"], -row["cost_micros"]),
        default=None,
    )
    campaign.write_json(
        out / "freeze.json",
        {
            "baseline": baseline,
            "candidates": candidates,
            "winner": winner,
            "gepa_version": metadata.version("gepa"),
            "optimizer_metric_calls": result.total_metric_calls,
            "optimizer_admitted": result.candidates,
            "meter": campaign.budget_report(campaign.DEFAULT_LEDGER, run),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--run", default="dec03-chrono-text-gepa-train")
    args = parser.parse_args()
    optimize(args.data, args.data / "text-gepa", args.run)
