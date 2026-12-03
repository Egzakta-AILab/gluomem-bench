"""Entrypoint for local controls and explicitly requested, budgeted optimization stages."""

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, is_dataclass
from decimal import Decimal
from importlib import metadata
from pathlib import Path

from .metering import SHARED_LIMIT, STUDENT, Ledger, MeteredModel, Rates, micros, post_json

HERE = Path(__file__).resolve().parent
DEFAULT_LEDGER = HERE.parents[2] / "tmp/deepseek-suite-50/openrouter.sqlite"
TEACHER = "gpt-6.1-terra"
PROFILES = {
    "pilot": {"metric_calls": 48, "attempts": 8},
    "heavy": {"metric_calls": 512, "attempts": 96},
}
# Conservative standard-tier ceilings include long prompts, cache writes and regional pricing.
TEACHER_RATES = Rates(Decimal("5.50"), Decimal("8.25"), 1_050_000)
STUDENT_RATES = Rates(Decimal("0.30"), Decimal("1.20"), 1_048_576)


def serial(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(type(value).__name__)


def write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, default=serial, indent=2), encoding="utf-8")
    temporary.replace(path)


def budget_report(path, run=None):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        settled, pending = db.execute("""SELECT COALESCE(SUM(actual),0),
            COALESCE(SUM(CASE WHEN actual IS NULL THEN held ELSE 0 END),0) FROM calls""").fetchone()
        report = {
            "ledger_accounted_usd": settled / 1e6,
            "outstanding_holds_usd": pending / 1e6,
            "prior_allowance_usd": 2,
            "available_usd": (SHARED_LIMIT - settled - pending) / 1e6,
        }
        if run:
            usage = defaultdict(list)
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='optimization_usage'"
            ).fetchone():
                return {**report, "run": {}}
            for role, basis, prompt, output, actual, held, latency in db.execute(
                """SELECT role,accounting,prompt,completion,actual,held,elapsed_ms
                   FROM calls JOIN optimization_usage USING(id) WHERE run=?""",
                (run,),
            ):
                usage[role].append((basis, prompt, output, actual, held, latency))
            report["run"] = {}
            for role, rows in usage.items():
                times = sorted(r[5] for r in rows if r[5] is not None)
                report["run"][role] = {
                    "requests": len(rows),
                    "input_tokens": sum(r[1] or 0 for r in rows),
                    "output_tokens": sum(r[2] or 0 for r in rows),
                    "accounting": sorted({r[0] for r in rows if r[0]}),
                    "accounted_usd": sum(r[3] or 0 for r in rows) / 1e6,
                    "pending_usd": sum(r[4] for r in rows if r[3] is None) / 1e6,
                    "received_p95_ms": times[math.ceil(0.95 * len(times)) - 1] if times else None,
                }
            for role, cached, reasoning, estimate, models in db.execute(
                """SELECT role,SUM(cached_tokens),SUM(reasoning_tokens),
                   SUM(standard_estimate_micros),GROUP_CONCAT(DISTINCT served_model)
                   FROM optimization_usage JOIN optimization_receipts USING(id)
                   WHERE run=? GROUP BY role""",
                (run,),
            ):
                report["run"][role].update(
                    cached_input_tokens=cached,
                    reasoning_tokens=reasoning,
                    teacher_standard_estimate_usd=None if estimate is None else estimate / 1e6,
                    served_models=models.split(",") if models else [],
                )
    return report


def export_writer(result, directory):
    """Emit the three runtime-loadable DSPy writer states as separate research arms."""
    from gluomem.config.app_config import load_config
    from gluomem.llm.bootstrap import save_json_artifact
    from gluomem.llm.modules import build_module

    config = load_config(
        overrides={"dspy.model": "deepseek-flash", f"dspy.tasks.{result.task}.module": "predict"}
    )
    for name in ("original", "manual", "gepa"):
        module = build_module(result.task, config)
        (predictor,) = module.predictors()
        signature = predictor.signature
        if signature is None:
            raise ValueError(f"Missing GluoMem signature for {result.task}")
        predictor.signature = signature.with_instructions(
            getattr(result, name).instructions
        )
        save_json_artifact(module, directory / name, result.task, model_ref="deepseek-flash")


def manifest(args):
    workload = args.workload_dir.resolve() if args.workload_dir else HERE / "fixtures"
    files = [
        *HERE.glob("*.py"),
        *(
            workload / name
            for name in (
                "manifest.json",
                "train_inputs.json",
                "train_expected.json",
                "dev_inputs.json",
                "dev_expected.json",
            )
        ),
        HERE.parent / "llm/fixtures/extraction_v1.json",
        HERE.parent / "llm/extraction_eval.py",
        HERE.parent / "llm/signatures.py",
    ]
    if args.writer_fixture:
        files.append(args.writer_fixture)
    if args.winner:
        files.append(args.winner.resolve())
    versions = {}
    for package in ("gepa", "dspy", "skydiscover", "gluomem", "gluomem-bench"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return {
        "stage": args.stage,
        "run": args.run,
        "seed": args.seed,
        "profile": args.profile,
        **PROFILES[args.profile],
        "teacher": TEACHER,
        "student": STUDENT,
        "cap_usd": str(args.cap_usd),
        "versions": versions,
        "python": sys.version.split()[0],
        "sha256": {
            str(f.relative_to(HERE.parent))
            if f.is_relative_to(HERE.parent)
            else str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files
        },
        "teacher_max_output": 4096,
        "student_max_output": 4096,
        "teacher_max_usd_per_million": [str(TEACHER_RATES.input), str(TEACHER_RATES.output)],
        "student_max_usd_per_million": [str(STUDENT_RATES.input), str(STUDENT_RATES.output)],
    }


def execute(args):
    from .discovery_loop import run_adaevolve, run_sweep
    from .evaluation import evaluate_policy

    conf = manifest(args)
    paid = args.stage in ("writer", "discovery", "reader")
    keys = {}
    models = {}
    ledger = None
    if paid:
        if args.cap_usd is None or not args.run:
            raise ValueError("Paid stages require --cap-usd and --run")
        if args.ledger.resolve() != DEFAULT_LEDGER.resolve():
            raise ValueError("Paid stages use the original campaign's shared budget ledger")
        if args.stage in ("writer", "discovery"):
            keys["teacher"] = os.environ["OPENAI_API_KEY"]
        if args.stage in ("writer", "reader"):
            keys["student"] = os.environ["OPENROUTER_API_KEY"]
    # An existing artifact directory is an explicit stop, including after interruption.
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "manifest.json", conf)

    def on_trace(row):
        with (args.out / "evaluations.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, default=serial) + "\n")

    try:
        if paid:
            fingerprint = hashlib.sha256(json.dumps(conf, sort_keys=True).encode()).hexdigest()
            ledger = Ledger(args.ledger, args.run, micros(args.cap_usd), fingerprint)
            models = {
                role: MeteredModel(
                    role=role,
                    key=key,
                    model=TEACHER if role == "teacher" else STUDENT,
                    rates=TEACHER_RATES if role == "teacher" else STUDENT_RATES,
                    ledger=ledger,
                    client=post_json,
                )
                for role, key in keys.items()
            }
        if args.stage == "reader":
            from .confirmation import _read_winner
            from .discovery_loop import MANUAL_BASELINE
            from .reader_probe import run_reader_probe

            selected, _ = _read_winner(args.winner)
            result = run_reader_probe(
                models["student"],
                selected=selected,
                incumbent=MANUAL_BASELINE,
                include_oracle=True,
                stress=args.profile == "heavy",
                max_output_tokens=conf["student_max_output"],
                on_trace=on_trace,
            )
        elif args.stage == "writer":
            from gluomem_bench.llm.extraction_eval import load_fixture

            from .gepa_loop import run_gepa

            result = run_gepa(
                teacher=models["teacher"],
                student=models["student"],
                fixture=load_fixture(args.writer_fixture) if args.writer_fixture else None,
                max_metric_calls=conf["metric_calls"],
                seed=args.seed,
                on_trace=on_trace,
                student_output_tokens=conf["student_max_output"],
                teacher_output_tokens=conf["teacher_max_output"],
            )
        else:
            kwargs = {"attempts": conf["attempts"], "seed": args.seed, "on_trace": on_trace}
            search = (
                run_sweep(**kwargs)
                if args.stage == "sweep"
                else run_adaevolve(
                    models["teacher"], max_output_tokens=conf["teacher_max_output"], **kwargs
                )
            )
            result = {"search": search, "dev": {}}
            for name, policy in (
                ("baseline", search.baseline.policy),
                ("selected", search.winner.policy),
            ):
                result["dev"][name] = {
                    lane: evaluate_policy(policy, split="dev", stress=stress)
                    for lane, stress in (("ordinary", False), ("stress", True))
                }
        write_json(args.out / "result.json", result)
        if args.stage == "writer":
            export_writer(result, args.out / "artifacts")
    finally:
        if ledger is not None:
            write_json(args.out / "usage.json", budget_report(args.ledger, args.run))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("preflight", "usage", "sweep", "writer", "discovery", "reader")
    )
    parser.add_argument("--profile", choices=PROFILES, default="pilot")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--run")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--cap-usd", type=Decimal)
    parser.add_argument("--writer-fixture", type=Path, help="Invented and cleared writer data only")
    parser.add_argument("--winner", type=Path, help="Frozen retrieval result for the reader probe")
    parser.add_argument("--workload-dir", type=Path, help="Versioned synthetic retrieval corpus")
    args = parser.parse_args()
    if args.stage in {"preflight", "usage"}:
        report = budget_report(args.ledger, args.run)
        if args.stage == "preflight":
            report.update(
                teacher=TEACHER,
                student=STUDENT,
                profiles=PROFILES,
                credentials={
                    k: bool(os.getenv(k)) for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY")
                },
            )
        print(json.dumps(report, indent=2))
    elif args.out is None:
        parser.error("Experiments require a fresh --out directory")
    elif args.stage == "reader" and not args.winner:
        parser.error("The reader requires the selected retrieval --winner result.json")
    else:
        from .evaluation import use_workload

        with use_workload(args.workload_dir):
            execute(args)


if __name__ == "__main__":
    main()
