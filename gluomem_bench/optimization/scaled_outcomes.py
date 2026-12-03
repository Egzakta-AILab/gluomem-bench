"""Freeze and compare reader/retriever configurations on native outcome panels."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from . import scaled_ada, scaled_gepa
from .campaign import write_json
from .multitask_live import SEED, LiveEvaluation, digest, key
from .multitask_objective import objective
from .scaled_rank import _CHANNELS, BASE, BYTE_BUDGET, RankCache, _validate

_METHODS = ("base", "manual", "random", "gepa", "ada")
_BUDGET = 8
_MARGIN = 0.05
_READERS = {
    "seed": SEED.instructions,
    "check": (
        "Use the supplied records to answer each part of the request. Check identities, dates "
        "and facts against the records, and state what is unclear when relevant. Follow the "
        "requested format and language."
    ),
    "direct": (
        "Answer the actual request directly in the requested format and language. Use the "
        "supplied records for factual details. Give the specific names, quantities and dates "
        "the question asks for, with only enough context to make the answer clear."
    ),
    "resolve": (
        "Identify what the request asks you to recall or do. Match records by person, time "
        "and topic, and resolve updates or conflicts when the timing supports it. Apply the "
        "user's constraints and answer in the requested format."
    ),
}


def _encoded(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class _Candidate:
    instructions: str
    program: dict

    def encode(self) -> str:
        return _encoded(asdict(self))


def _panel(cases, count: int) -> tuple:
    cases = tuple(cases)
    if len(cases) != count or len(set(map(key, cases))) != count:
        raise ValueError(f"Outcome panel requires {count} distinct native questions")
    return cases


def _readers(extra: dict | None) -> dict:
    readers = _READERS.copy()
    for name, prompt in (extra or {}).items():
        if not isinstance(name, str) or not name.isidentifier() or name in readers:
            raise ValueError("Additional reader variants must have new identifier names")
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 600:
            raise ValueError("Additional reader variants must contain at most 600 characters")
        if prompt.strip() in readers.values():
            raise ValueError("Reader variants must be distinct")
        readers[name] = prompt.strip()
    return readers


class _Phase:
    def __init__(self, name, cases, rank_policies, readers, model, grader, out):
        self.name = name
        self.cases = cases
        self.rank_policies = rank_policies
        self.readers = readers
        self.model, self.grader, self.out = model, grader, out
        self.rank_cache = RankCache(cases)
        self.results = {}

    def evaluate(self, configuration: dict) -> dict:
        signature = _encoded(configuration)
        if signature not in self.results:
            candidate, evaluator = self._start(configuration, len(self.results))
            self._finish(signature, evaluator, evaluator.score(candidate, self.cases))
        return self.results[signature]

    def _start(self, configuration, index):
        candidate = _Candidate(
            self.readers[configuration["reader"]],
            self.rank_policies[configuration["retrieval"]],
        )
        arm = f"outcome.{self.name}.{index:02d}"
        with (self.out / "candidate-starts.jsonl").open("a", encoding="utf-8") as log:
            log.write(
                _encoded(
                    {
                        "arm": arm,
                        "configuration": configuration,
                        "candidate": digest(candidate.encode()),
                    }
                )
                + "\n"
            )
        evaluator = LiveEvaluation(
            self.model,
            self.grader,
            self.out,
            packet_factory=self._packet,
            arm=arm,
            record_failures=True,
        )
        return candidate, evaluator

    def _finish(self, signature, evaluator, objective):
        statuses = {}
        for receipt in evaluator.cache.values():
            status = receipt["status"]
            statuses[status] = statuses.get(status, 0) + 1
        report = {
            **objective,
            "macro_fitness": objective["fitness"],
            "fitness": 0.8 * objective["fitness"] + 0.2 * objective["worst_dataset"],
            "arm": evaluator.arm,
            "grade_statuses": statuses,
        }
        self.results[signature] = report

    def interleave(self, configurations, seed):
        jobs = {
            signature: self._start(json.loads(signature), index)
            for index, signature in enumerate(dict.fromkeys(map(_encoded, configurations)))
        }
        shared_lock = next(iter(jobs.values()))[1].lock
        for _, evaluator in jobs.values():
            evaluator.lock = shared_lock
        rng = random.Random(seed)
        cases = list(self.cases)
        rng.shuffle(cases)

        def work(item):
            signature, candidate, evaluator, case = item
            evaluator.score_one(candidate, case, signature)

        def schedule():
            arms = [
                (digest(candidate.encode()), candidate, evaluator)
                for candidate, evaluator in jobs.values()
            ]
            for case in cases:
                rng.shuffle(arms)
                for signature, candidate, evaluator in arms:
                    yield signature, candidate, evaluator, case

        with ThreadPoolExecutor(max_workers=6) as pool:
            for _ in pool.map(work, schedule()):
                pass
        roster = tuple(map(key, self.cases))
        for signature, (_, evaluator) in jobs.items():
            results = {case_key: receipt for (_, case_key), receipt in evaluator.cache.items()}
            self._finish(signature, evaluator, objective(roster, results))

    def _packet(self, case, program):
        packet = self.rank_cache.packet(case, program)
        if packet.bytes_used > BYTE_BUDGET or len(packet.text.encode("utf-8")) > BYTE_BUDGET:
            raise ValueError("Rank policy exceeded the 4 KiB evidence packet budget")
        return packet

    def trials(self) -> list[dict]:
        return [
            {"configuration": json.loads(signature), **report}
            for signature, report in self.results.items()
        ]


def _choose(validation: dict) -> dict:
    baseline = validation["base"]
    baseline_configuration = _encoded(baseline["configuration"])
    screen = {}
    for name in _METHODS:
        result = validation[name]
        deltas = {
            family: result["datasets"][family] - score
            for family, score in baseline["datasets"].items()
        }
        screen[name] = {
            "family_deltas": deltas,
            "passes": all(value >= -_MARGIN - 1e-12 for value in deltas.values()),
        }
    challengers = [
        name
        for name in _METHODS[1:]
        if _encoded(validation[name]["configuration"]) != baseline_configuration
    ]
    ranked = sorted(challengers, key=lambda name: -validation[name]["fitness"])
    approved = [
        name
        for name in ranked
        if screen[name]["passes"] and validation[name]["fitness"] > baseline["fitness"]
    ]
    return {
        "selected": approved[0] if approved else "base",
        "top_challenger": ranked[0] if ranked else None,
        "noninferiority_margin": _MARGIN,
        "screen": screen,
    }


def run_outcomes(
    discovery,
    validation,
    confirmation,
    nominees,
    model,
    grader,
    out,
    *,
    python,
    reader_variants=None,
    seed=42,
) -> dict:
    """Run fixed 64/128/448 question stages with matched native task grading.

    `nominees` maps base, manual, random, gepa and ada to executable rank policies.
    `model` is the caller-owned DeepSeek transport used for answers and native judgments.
    Per-policy phase results and trial receipts are written beneath `out`.
    """
    discovery, validation, confirmation = (
        _panel(discovery, 64),
        _panel(validation, 128),
        _panel(confirmation, 448),
    )
    phases = {"discovery": discovery, "validation": validation, "confirmation": confirmation}
    prior_groups = set()
    families = set()
    for cases in phases.values():
        groups = {(case.dataset, case.group) for case in cases}
        panel_families = {case.dataset for case in cases}
        if prior_groups & groups:
            raise ValueError("Outcome panels must be disjoint by history group")
        if families and panel_families != families:
            raise ValueError("Every outcome panel must cover the same benchmark families")
        families = panel_families
        prior_groups.update(groups)
    if nominees.keys() != set(_METHODS) or nominees["base"] != BASE:
        raise ValueError("Expected the baseline and four named rank-policy nominees")
    readers = _readers(reader_variants)
    rank_policies = {}
    rank_aliases = {}
    rank_names = {}
    for name in _METHODS:
        policy = dict(nominees[name])
        _validate(policy)
        if len(_CHANNELS[policy["ranker"]]) == 1:
            policy["fusion"] = BASE["fusion"]
        canonical = _encoded(policy)
        archive_name = rank_names.setdefault(canonical, name)
        rank_aliases[name] = archive_name
        rank_policies[archive_name] = policy

    controls = {name: {"retrieval": rank_aliases[name], "reader": "seed"} for name in _METHODS}
    base = controls["base"]
    space = {"retrieval": list(rank_policies), "reader": list(readers)}
    options = [{"retrieval": rank, "reader": reader} for rank, reader in product(*space.values())]
    if len(options) < _BUDGET:
        raise ValueError("Outcome search requires eight distinct reader/retriever configurations")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(
        (out / file).exists()
        for file in (
            "outcomes-manifest.json",
            "trials.jsonl",
            "candidate-starts.jsonl",
        )
    ):
        raise ValueError("Outcome campaign needs a fresh output directory")
    write_json(
        out / "outcomes-manifest.json",
        {
            "seed": seed,
            "attempts_per_method": _BUDGET,
            "packet_bytes": BYTE_BUDGET,
            "model": getattr(model, "model", None),
            "judge_model": getattr(grader, "judge_model", None),
            "objective": {"family_task_group_macro": 0.8, "worst_family": 0.2},
            "noninferiority_margin": _MARGIN,
            "reader_instructions": readers,
            "rank_policies": rank_policies,
            "rank_aliases": rank_aliases,
            "space": space,
            "rosters": {
                name: [asdict(key(case)) for case in cases] for name, cases in phases.items()
            },
        },
    )

    train = _Phase("discovery", discovery, rank_policies, readers, model, grader, out)
    random_options = [
        base,
        *random.Random(seed).sample([option for option in options if option != base], _BUDGET - 1),
    ]
    random_scores = [train.evaluate(policy)["fitness"] for policy in random_options]
    random_winner = max(zip(random_scores, random_options, strict=True), key=lambda row: row[0])[1]
    gepa = scaled_gepa.search(base, space, train.evaluate, attempts=_BUDGET, seed=seed)
    ada = scaled_ada.search(
        base,
        space,
        train.evaluate,
        attempts=_BUDGET,
        seed=seed,
        python=python,
    )
    finalists = controls | {"random": random_winner, "gepa": gepa["winner"], "ada": ada["winner"]}
    write_json(
        out / "discovery-results.json",
        {
            "random": {"evaluations": random_options, "winner": random_winner},
            "gepa": gepa,
            "ada": ada,
            "deduplicated_trials": train.trials(),
        },
    )
    del train

    write_json(out / "validation-manifest.json", {"frozen_discovery_finalists": finalists})
    dev = _Phase("validation", validation, rank_policies, readers, model, grader, out)
    dev_results = {
        name: {"configuration": policy, **dev.evaluate(policy)}
        for name, policy in finalists.items()
    }
    selection = _choose(dev_results)
    selected = finalists[selection["selected"]]
    ablations = {}
    if selected["reader"] != base["reader"] and selected["retrieval"] != base["retrieval"]:
        for name, policy in (
            ("reader_only", base | {"reader": selected["reader"]}),
            ("rank_only", base | {"retrieval": selected["retrieval"]}),
        ):
            ablations[name] = {"configuration": policy, **dev.evaluate(policy)}
    write_json(
        out / "validation-results.json",
        {
            "results": dev_results,
            "selection": selection,
            "ablations": ablations,
            "deduplicated_trials": dev.trials(),
        },
    )
    del dev

    confirm_names = dict.fromkeys(("base", "random", "gepa", "ada", selection["selected"]))
    if selection["selected"] == "base" and selection["top_challenger"] is not None:
        confirm_names[selection["top_challenger"]] = None
    confirm_arms = {name: finalists[name] for name in confirm_names if name is not None}
    write_json(
        out / "confirmation-manifest.json",
        {
            "frozen_arms": confirm_arms,
            "validation_selection": selection,
        },
    )
    locked = _Phase("confirmation", confirmation, rank_policies, readers, model, grader, out)
    locked.interleave(confirm_arms.values(), seed)
    confirmation_results = {
        name: {"configuration": policy, **locked.evaluate(policy)}
        for name, policy in confirm_arms.items()
    }
    result = {
        "selection": selection,
        "validation": dev_results,
        "ablations": ablations,
        "confirmation": confirmation_results,
        "confirmation_unique_arms": len(locked.results),
    }
    write_json(out / "outcomes-result.json", result)
    return result
