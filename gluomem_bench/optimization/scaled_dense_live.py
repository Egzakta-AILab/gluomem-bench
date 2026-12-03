"""Replay frozen MiniLM evidence against the scaled campaign's native panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from . import campaign, metering
from .multitask_grading import build_grader
from .multitask_live import SEED, LiveEvaluation, digest, key
from .multitask_objective import TaskKey, objective
from .scaled_campaign_report import _compare, _json_rows, _meter_rows, _stage, _usage, robustness
from .scaled_dense import CHANNEL_DEPTH, MAX_TOKENS, MiniLMReranker
from .scaled_panels import build_panels
from .scaled_rank import BYTE_BUDGET, RankCache

RUN = "dec03-scaled-dense-v1"
CAP = 1_500_000
WORKERS = 3
CPU_THREADS = 4
PHASE_SIZES = {"validation": 128, "confirmation": 448}
_EPSILON = 1e-12


@dataclass(frozen=True)
class _Candidate:
    instructions: str
    program: dict

    def encode(self):
        return json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)


class _TimedReranker(MiniLMReranker):
    def _encode(self, texts):
        self.encoded_texts = len(texts)
        start = time.perf_counter()
        result = super()._encode(texts)
        self.encode_s = time.perf_counter() - start
        return result


def _freeze(directory, snapshot):
    panel_path = directory / "panels.json"
    content = (directory / "dense" / "freeze.json").read_bytes()
    freeze = json.loads(content)
    policy = freeze["policy"]
    if (
        freeze["run"] != RUN
        or freeze["panels"] != PHASE_SIZES
        or freeze["packet_bytes"] != BYTE_BUDGET
        or freeze["max_simultaneous_requests"] != WORKERS
        or metering.micros(freeze["model_cap_usd"]) != CAP
        or policy["checkpoint_revision"] != snapshot.name
        or policy["ranker"] != "minilm_plain"
        or policy["candidate_depth_per_channel"] != CHANNEL_DEPTH
        or policy["encoder_max_tokens"] != MAX_TOKENS
        or policy["cpu_threads"] != CPU_THREADS
        or freeze["reader"]
        != {
            "instructions": SEED.instructions,
            "reader_model": campaign.STUDENT,
            "native_judge_model": campaign.STUDENT,
        }
        or freeze["panel_file_sha256"] != hashlib.sha256(panel_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Dense run settings or panel hash differ from the frozen manifest")
    return freeze, hashlib.sha256(content).hexdigest()


def _dense_gate(roster, baseline, dense):
    common = tuple(
        item
        for item in roster
        if baseline.get(item, {}).get("value") is not None
        and dense.get(item, {}).get("value") is not None
    )
    planned = {(item.dataset, item.task) for item in roster}
    observed = {(item.dataset, item.task) for item in common}
    if planned != observed:
        return {
            "pass": False,
            "complete_pairs": len(common),
            "reason": "At least one frozen family/task has no complete native pair",
            "tasks_without_pairs": sorted(planned - observed),
        }
    old, new = (
        objective(common, {item: grades[item] for item in common}) for grades in (baseline, dense)
    )
    macro_gain = new["fitness"] - old["fitness"]
    worst_gain = new["worst_dataset"] - old["worst_dataset"]
    deltas = {name: score - old["datasets"][name] for name, score in new["datasets"].items()}
    gates = {
        "macro_nondecrease_or_worst_family_gain": (
            macro_gain >= -_EPSILON or worst_gain >= 0.05 - _EPSILON
        ),
        "no_family_drop_above_7_5pp": all(delta >= -0.075 - _EPSILON for delta in deltas.values()),
    }
    return {
        "pass": all(gates.values()),
        "complete_pairs": len(common),
        "macro_delta": macro_gain,
        "worst_family_delta": worst_gain,
        "family_deltas": deltas,
        "gates": gates,
    }


def _wait_for_base(directory, phase, roster, deadline):
    live = directory / "live"
    while time.monotonic() < deadline:
        starts = [
            row
            for row in _json_rows(live, "candidate-starts.jsonl")
            if row["arm"].startswith(f"outcome.{phase}.")
            and row["configuration"] == {"reader": "seed", "retrieval": "base"}
        ]
        if len(starts) > 1:
            raise ValueError(f"Multiple baseline arms registered in {phase}")
        if starts:
            arm = starts[0]["arm"]
            candidate = starts[0]["candidate"]
            grades = {}
            for row in _json_rows(live, "trials.jsonl"):
                if row["arm"] != arm:
                    continue
                item = TaskKey(*(row[field] for field in ("dataset", "task", "group", "example")))
                if item in grades or item not in roster or row["candidate"] != candidate:
                    raise ValueError(f"Invalid canonical baseline receipt in {phase}")
                grades[item] = row
            if len(grades) == len(roster):
                return arm, grades
        time.sleep(15)
    raise TimeoutError("Canonical matched baseline receipts are still incomplete")


def _resources(run, arm):
    rows = (
        row
        for row in _meter_rows(campaign.DEFAULT_LEDGER, (run,))
        if row["stage"].endswith(f".{arm}")
    )
    grouped = {"reader": [], "grader": []}
    for row in rows:
        grouped[_stage(row)].append(row)
    return {name: _usage(calls) for name, calls in grouped.items()}


def _evaluate(directory, cases, phase, candidate, reranker, student, grader):
    arm = f"dense.{phase}.00"
    wall = time.perf_counter()
    cpu = time.process_time()
    tick = wall
    cache = RankCache(cases)
    lexical_s = time.perf_counter() - tick
    tick = time.perf_counter()
    rankings = reranker.rank_many(cases, lexical=cache)
    ranking_s = time.perf_counter() - tick
    tick = time.perf_counter()
    packets = {key(case): rank.packet() for case, rank in zip(cases, rankings, strict=True)}
    pack_s = time.perf_counter() - tick
    if any(
        packet.bytes_used != len(packet.text.encode("utf-8")) or packet.bytes_used > BYTE_BUDGET
        for packet in packets.values()
    ):
        raise ValueError("Prepared dense packet violates the exact 4 KiB UTF-8 budget")
    timing = {
        "cases": len(cases),
        "lexical_index_and_queries_s": lexical_s,
        "dense_shortlist_embedding_and_rerank_s": ranking_s,
        "miniLM_embedding_s": reranker.encode_s,
        "dense_nonencoder_setup_and_query_dot_products_s": max(0, ranking_s - reranker.encode_s),
        "packet_pack_s": pack_s,
        "batch_wall_s": time.perf_counter() - wall,
        "batch_process_cpu_s": time.process_time() - cpu,
        "unique_query_and_source_texts_encoded": reranker.encoded_texts,
        "shortlist_slots": sum(len(rank.dense_shortlist) for rank in rankings),
    }
    del cache, rankings
    campaign.write_json(directory / f"{phase}-local-timing.json", timing)
    print(f"{phase}: prepared {len(packets)} frozen dense packets", flush=True)

    evaluator = LiveEvaluation(
        student,
        grader,
        directory,
        packet_factory=lambda case, _: packets[key(case)],
        arm=arm,
        record_failures=True,
    )
    signature = digest(candidate.encode())

    def score(case):
        return evaluator.score_one(candidate, case, signature)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = dict(pool.map(score, cases))
    roster = tuple(map(key, cases))
    if results.keys() != set(roster):
        raise ValueError("Dense evaluation returned incomplete grade receipts")
    campaign.write_json(
        directory / f"{phase}-dense-complete.json",
        {
            "arm": arm,
            "registered_grade_receipts": len(results),
            "objective": objective(roster, results),
            "resources": _resources(RUN, arm),
        },
    )
    return arm, roster, results, timing


def run(directory, roots, snapshot, *, wait_minutes):
    freeze, fingerprint = _freeze(directory, snapshot)
    out = directory / "dense"
    if any(
        (out / name).exists() for name in ("trials.jsonl", "usage.json", "validation-result.json")
    ):
        raise ValueError("Dense live lane already started; avoid duplicate provider dispatch")
    bench = Path(__file__).resolve().parents[2]
    _, _, validation, confirmation, _ = build_panels(roots, bench)
    frozen = json.loads((directory / "panels.json").read_bytes())
    phases = {"validation": validation, "confirmation": confirmation}
    if any(
        len(cases) != PHASE_SIZES[name] or [asdict(key(case)) for case in cases] != frozen[name]
        for name, cases in phases.items()
    ):
        raise ValueError("Dense run must reuse exactly the canonical held-out rosters")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    cpu = time.process_time()
    wall = time.perf_counter()
    reranker = _TimedReranker(snapshot, cpu_threads=CPU_THREADS)
    model_load = {
        "model_load_wall_s": time.perf_counter() - wall,
        "model_load_process_cpu_s": time.process_time() - cpu,
    }
    campaign.write_json(out / "model-load-timing.json", model_load)
    grader = build_grader(roots, judge_model=campaign.STUDENT)
    credential = os.environ["OPENROUTER_API_KEY"]
    ledger = metering.Ledger(campaign.DEFAULT_LEDGER, RUN, CAP, fingerprint)
    student = metering.MeteredModel(
        role="student",
        key=credential,
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        client=metering.post_json,
        ledger=ledger,
    )
    candidate = _Candidate(SEED.instructions, freeze["policy"])
    result = {
        "freeze_sha256": fingerprint,
        "design": "Provider-matched nonconcurrent canonical BASE receipts; only retrieval changed.",
        "model_load": model_load,
    }
    try:
        for phase, cases in phases.items():
            arm, roster, grades, timing = _evaluate(
                out, cases, phase, candidate, reranker, student, grader
            )
            print(f"{phase}: dense receipts complete; awaiting matched BASE receipts", flush=True)
            base_arm, baseline = _wait_for_base(
                directory, phase, set(roster), time.monotonic() + 60 * wait_minutes
            )
            base_usage = _resources("dec03-scaled-outcomes-v1", base_arm)
            dense_usage = _resources(RUN, arm)
            phase_result = {
                "baseline_arm": base_arm,
                "dense_arm": arm,
                "questions": len(roster),
                "baseline_resources": base_usage,
                "dense_resources": dense_usage,
                "retrieval_cpu_and_wall": timing,
                "comparison": _compare(
                    roster,
                    baseline,
                    grades,
                    base_usage["reader"],
                    dense_usage["reader"],
                    robustness,
                ),
            }
            if phase == "validation":
                phase_result["predeclared_confirmation_gate"] = _dense_gate(
                    roster, baseline, grades
                )
            result[phase] = phase_result
            campaign.write_json(out / f"{phase}-result.json", phase_result)
            if phase == "validation":
                gate = phase_result["predeclared_confirmation_gate"]
                print(f"Dense validation confirmation gate: {gate['pass']}", flush=True)
                if not gate["pass"]:
                    result["status"] = "validation_only_gate_failed"
                    break
        else:
            result["status"] = "confirmation_complete"
        campaign.write_json(out / "result.json", result)
        return result
    finally:
        campaign.write_json(
            out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--baseline-wait-minutes", type=int, default=90)
    args = parser.parse_args()
    if args.baseline_wait_minutes < 1:
        parser.error("Baseline wait must be positive")
    run(args.campaign, args.data_dir, args.snapshot, wait_minutes=args.baseline_wait_minutes)


if __name__ == "__main__":
    main()
