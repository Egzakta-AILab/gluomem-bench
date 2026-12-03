"""Multi-fidelity policy search: cheap annotated retrieval, then native answer utility."""

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from . import campaign, metering, scaled_ada, scaled_gepa
from .multitask_grading import build_grader
from .multitask_live import digest, key
from .scaled_rank import BASE, SPACE, RankCache

SEEDS = (42, 187)
ATTEMPTS = 32
MANUAL = {**BASE, "ranker": "word_char", "fusion": "rrf60", "depth": 160}


def signature(policy):
    return json.dumps(policy, sort_keys=True)


def effective(p):
    return (
        {**p, "fusion": "rrf60"}
        if p["ranker"] in {"word", "phrase", "char", "window1", "window2"}
        else p
    )


class Proxy:
    def __init__(self, rows):
        self.rows = rows
        self.index = RankCache(rows)
        self.cache = {}

    def __call__(self, policy):
        policy = effective(policy)
        sig = signature(policy)
        if sig in self.cache:
            return self.cache[sig]
        cells = defaultdict(lambda: defaultdict(list))
        for r in self.rows:
            target = set(r.support_ids)
            packed = set(self.index.packet(r, policy).ids)
            shortlist = set(self.index.candidate_ids(r, policy, limit=20))
            coverage = len(target & packed) / len(target)
            hit = target <= packed
            top = target <= shortlist
            cells[r.dataset, r.task][r.group].append(
                (
                    0.65 * hit + 0.25 * coverage + 0.10 * top,
                    float(not top),
                    float(top and not hit),
                    float(not hit),
                    coverage,
                )
            )
        strata = []
        metrics = ("fitness", "miss_at_20", "packing_drops", "incomplete", "evidence_recall")
        for (dataset, task), groups in sorted(cells.items()):
            vals = [tuple(map(fmean, zip(*rows, strict=True))) for rows in groups.values()]
            strata.append(
                dict(
                    dataset=dataset,
                    task=task,
                    **dict(zip(metrics, map(fmean, zip(*vals, strict=True)), strict=True)),
                    groups=len(groups),
                    rows=sum(len(v) for v in groups.values()),
                )
            )
        byfamily = defaultdict(list)
        for cell in strata:
            byfamily[cell["dataset"]].append(cell["fitness"])
        families = {n: fmean(scores) for n, scores in byfamily.items()}
        report = dict(
            fitness=0.80 * fmean(families.values()) + 0.20 * min(families.values()),
            strata=strata,
            families=families,
        )
        self.cache[sig] = report
        return report


def teacher_model(ledger):
    return metering.MeteredModel(
        role="teacher",
        key=os.environ["OPENAI_API_KEY"],
        model=campaign.TEACHER,
        rates=campaign.TEACHER_RATES,
        client=metering.post_json,
        ledger=ledger,
    )


def rank_proposer(model, method):
    def propose(*args):
        if method == "gepa":
            payload = args[0]
            parent = payload["parent"]
            observations = payload["training_feedback"]
        else:
            parent, feedback = args
            observations = feedback.get("strata", [])
        # An allowlist prevents examples, source strings and free-text traces entering the teacher.
        trace = [
            {
                k: v
                for k, v in row.items()
                if k
                in {
                    "dataset",
                    "task",
                    "fitness",
                    "miss_at_20",
                    "packing_drops",
                    "incomplete",
                    "evidence_recall",
                    "groups",
                    "rows",
                }
                and isinstance(v, (int, float, str))
            }
            for row in observations
            if isinstance(row, dict)
        ]
        content = {"space": SPACE, "parent": parent, "train": trace}
        with metering.trace_scope("scaled.reflect." + method):
            answer = model(
                [
                    {
                        "role": "system",
                        "content": (
                            "Propose one complete JSON retrieval policy in the supplied discrete "
                            "space. Improve complete evidence under a fixed 4096-byte context and "
                            "worst-family utility. Change ranking or packing based on missed "
                            "evidence. Return only the policy object."
                        ),
                    },
                    {"role": "user", "content": json.dumps(content)},
                ],
                max_output_tokens=768,
            )
        try:
            value = json.loads(answer.strip().removeprefix("```json").removesuffix("```").strip())
        except ValueError:
            return parent
        if (
            not isinstance(value, dict)
            or set(value) != set(SPACE)
            or any(
                type(value[k]) is not type(opts[0]) or value[k] not in opts
                for k, opts in SPACE.items()
            )
        ):
            return parent
        return effective(value)

    return propose


def draw_random(evaluate, seed):
    rng = random.Random(seed)
    tested = {signature(BASE): evaluate(BASE)["fitness"]}
    while len(tested) < ATTEMPTS:
        proposal = effective({k: rng.choice(v) for k, v in SPACE.items()})
        sig = signature(proposal)
        if sig not in tested:
            tested[sig] = evaluate(proposal)["fitness"]
    winner = max(tested, key=tested.__getitem__)
    return {
        "method": "random",
        "winner": json.loads(winner),
        "winner_fitness": tested[winner],
        "tested": tested,
        "distinct_evaluations": len(tested),
    }


def run_rank(rows, out, ledger, python):
    start = perf_counter()
    score = Proxy(rows)
    init_seconds = perf_counter() - start
    summaries = {}
    nominees = {"base": BASE, "manual": MANUAL}
    model = teacher_model(ledger)
    for method in ("random", "gepa", "ada"):
        best = None
        for seed in SEEDS:
            teacher = rank_proposer(model, method) if seed == SEEDS[0] else None
            if method == "random":
                result = draw_random(score, seed)
            elif method == "gepa":
                result = scaled_gepa.search(
                    BASE, SPACE, score, attempts=ATTEMPTS, seed=seed, teacher=teacher
                )
            else:
                result = scaled_ada.search(
                    BASE,
                    SPACE,
                    score,
                    attempts=ATTEMPTS,
                    seed=seed,
                    teacher=teacher,
                    python=python,
                    validate=lambda p: effective(p) == p,
                )
            winner = result["winner"]
            tag = f"{method}-{seed}"
            campaign.write_json(out / (tag + ".json"), result)
            summaries[tag] = {"policy": winner, **score(winner)}
            if best is None or score(winner)["fitness"] > score(best)["fitness"]:
                best = winner
        nominees[method] = best
    report = {
        "nominees": nominees,
        "objective": {n: score(p) for n, p in nominees.items()},
        "runs": summaries,
        "attempts_per_seed": ATTEMPTS,
        "seeds": SEEDS,
        "unique_effective_policies_scored": len(score.cache),
        "training_rows": len(rows),
        "index_build_s": init_seconds,
        "rank_phase_s": perf_counter() - start,
    }
    campaign.write_json(out / "summary.json", report)
    # Produce two reader instruction candidates using aggregate evidence diagnostics only.
    aggregate = {n: r["families"] for n, r in report["objective"].items()}
    variants = {}
    for name, lens in (
        ("terra_evidence", "completeness for multi-part tasks and grounded answers"),
        ("terra_daily", "preferences, updated facts, temporal ordering and calibrated abstention"),
    ):
        with metering.trace_scope("scaled.reader_proposal"):
            answer = model(
                [
                    {
                        "role": "system",
                        "content": (
                            "Write a short general-purpose memory reader instruction (maximum 110 "
                            "words). Use retrieved records as evidence. Respect the actual user's "
                            "format and language. Do not mention benchmarks, scores or example "
                            "data. Return plain instruction text."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"training_family_scores": aggregate, "emphasis": lens}
                        ),
                    },
                ],
                max_output_tokens=700,
            )
        if len(answer.split()) <= 125 and not any(
            n in answer.casefold() for n in ("locomo", "longmemeval", "beam", "memoryagentbench")
        ):
            variants[name] = answer.strip()
    campaign.write_json(out / "reader_variants.json", variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("panels", "rank", "live"))
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sky-python", type=Path, required=True)
    args = parser.parse_args()
    from .scaled_panels import build_panels

    bench = Path(__file__).resolve().parents[2]
    proxy, discovery, validation, confirmation, audit = build_panels(args.data_dir, bench)
    from dataclasses import asdict

    rosters = {
        n: [asdict(key(r)) for r in rows]
        for n, rows in (
            ("proxy", proxy),
            ("discovery", discovery),
            ("validation", validation),
            ("confirmation", confirmation),
        )
    }
    args.out.mkdir(parents=True, exist_ok=True)
    roster_path = args.out / "panels.json"
    if roster_path.exists():
        if json.loads(roster_path.read_text(encoding="utf-8")) != rosters:
            raise ValueError("Frozen roster mismatch")
    else:
        campaign.write_json(roster_path, rosters)
        campaign.write_json(args.out / "audit.json", audit)
    if args.phase == "panels":
        return
    rank = args.phase == "rank"
    directory = args.out / ("retrieval" if rank else "live")
    directory.mkdir(exist_ok=False)
    run = "dec03-scaled-rank-v1" if rank else "dec03-scaled-outcomes-v1"
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER,
        run,
        6_500_000 if rank else 5_500_000,
        digest(signature(rosters) + args.phase),
    )
    try:
        if rank:
            run_rank(proxy, directory, ledger, args.sky_python.resolve())
        else:
            from .scaled_outcomes import run_outcomes

            retrieval = args.out / "retrieval"
            nominees = json.loads((retrieval / "summary.json").read_text(encoding="utf-8"))[
                "nominees"
            ]
            variants = json.loads((retrieval / "reader_variants.json").read_text(encoding="utf-8"))
            # Keep the stored teacher responses intact. Only valid reader programs enter search.
            variants = {name: prompt for name, prompt in variants.items() if len(prompt) <= 600}
            student = metering.MeteredModel(
                role="student",
                key=os.environ["OPENROUTER_API_KEY"],
                model=campaign.STUDENT,
                rates=campaign.STUDENT_RATES,
                client=metering.post_json,
                ledger=ledger,
            )
            run_outcomes(
                discovery,
                validation,
                confirmation,
                nominees,
                student,
                build_grader(args.data_dir, judge_model=campaign.STUDENT),
                directory,
                python=args.sky_python.resolve(),
                reader_variants=variants,
            )
    finally:
        campaign.write_json(
            directory / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, run)
        )


if __name__ == "__main__":
    main()
