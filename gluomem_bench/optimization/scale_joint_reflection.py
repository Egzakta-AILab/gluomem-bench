"""Terra-reflected two-rule budget routing on the archived seven-family replay."""

import hashlib
import itertools
import json
import os
import random
import socket
from collections import Counter
from contextlib import closing
from pathlib import Path

from dotenv import dotenv_values

from . import campaign, decision_reader, metering, scaled_ada, scaled_gepa
from . import scale_joint_budget as joint
from .chrono_reader import SECRET_PATH, open_ledger, sha

OUT = joint.OUT.parent / "joint-reflection"
RUN = "dec03-scale-joint-reflection-v1"
CAP = 1_250_000
SEEDS = (31, 89)
ATTEMPTS = 24
MAX_TEACHER_TURNS = 18
MAX_TEACHER_BYTES = 12_288
OUTPUT = 420
METHODS = ("gepa", "ada", "random")

# Numeric features and thresholds come from the earlier preregistered serving policy.
ATOMS = dict.fromkeys(
    [
        (signal, operator, cutoff)
        for signal, operator, cutoff in itertools.product(
            joint.SPACE["signal"], ("<", ">="), joint.SPACE["cutoff"]
        )
    ]
    + [
        ("coverage", ">=", 50),
        ("coverage", ">=", 80),
        ("query_terms", "<=", 48),
        ("small_bytes", ">=", 85),
        ("small_lines", ">=", 30),
    ]
)
TESTS = {
    f"{signal}{operator}{cutoff}": (signal, operator, cutoff) for signal, operator, cutoff in ATOMS
}
SPACE = {"first": list(TESTS), "second": list(TESTS), "join": ["AND", "OR"]}
BASE = {"first": "query_terms<30", "second": "coverage>=50", "join": "AND"}
PROMPT = (
    "Propose an executable two-test policy for choosing a 2048-byte memory packet. "
    "Use 4096 bytes otherwise. Return exactly one JSON object with string keys first, "
    "second, join. Choose each test from allowed_tests and join from AND, OR. "
    "Seek at least 10% reader token savings with <=1 percentage point mean utility loss, "
    "<=4 points worst family or abstention-stratum loss, and no added unsafe fills, "
    "stale outputs, false abstentions, or missing grades. Lower coverage and fragmentation "
    "may signal that more evidence is useful. Use the discovery aggregates to propose "
    "a constructive alternative, and do not simply copy the parent."
)


def small(policy, features):
    if policy is None:
        return False
    if policy == "all":
        return True

    def passes(test):
        signal, operator, cutoff = TESTS[test]
        value = features[signal]
        if operator == "<":
            return value < cutoff
        if operator == "<=":
            return value <= cutoff
        return value >= cutoff

    first = passes(policy["first"])
    return (
        first and passes(policy["second"])
        if policy["join"] == "AND"
        else first or passes(policy["second"])
    )


def measure(population, policy):
    grades = {}
    tokens = cost = compact = 0
    safety = Counter(dict.fromkeys(joint.SAFETY, 0))
    for case, features, lanes in population:
        short = small(policy, features)
        item = lanes[2048 if short else 4096]
        grades[case] = item
        compact += short
        tokens += item["tokens"]
        cost += item["micros"]
        for name in joint.SAFETY:
            safety[name] += item.get(name, 0)
    return joint.objective(tuple(grades), grades) | {
        "tokens": tokens,
        "micros": cost,
        "short": compact,
        "safety": dict(safety),
        "n": len(grades),
    }


def freeze_design():
    OUT.mkdir(parents=True, exist_ok=True)
    files = [
        Path(__file__),
        Path(joint.__file__),
        Path(scaled_ada.__file__),
        Path(scaled_gepa.__file__),
        joint.OUT / "design.json",
        joint.OUT / "selection.json",
    ]
    for split in ("discovery", "validation", "confirmation"):
        files.extend(
            [
                joint.turn_efficiency.OUT / split / "plan.json",
                joint.turn_efficiency.OUT / split / "grades.jsonl",
                joint.turn_efficiency.MIXED / split / "grades.jsonl",
            ]
        )
    for family in ("persona", "meetings"):
        files.extend([joint.TRANSFER / family / "answers.json", joint.PRIVATE / f"{family}.json"])
    design = {
        "status": (
            "follow-up on archived grades; earlier policy validation and confirmation are known"
        ),
        "inputs_sha256": {
            path.relative_to(joint.TRANSFER.parents[3]).as_posix(): (
                decision_reader.digest_file(path) if path.exists() else None
            )
            for path in files
        },
        "seeds": list(SEEDS),
        "attempts_per_method_seed": ATTEMPTS,
        "methods": list(METHODS),
        "space": SPACE,
        "baseline_seed": BASE,
        "teacher": campaign.TEACHER,
        "teacher_system_instructions": PROMPT,
        "teacher_cap_micros": CAP,
        "teacher_turns": MAX_TEACHER_TURNS,
        "max_teacher_bytes": MAX_TEACHER_BYTES,
        "teacher_max_output": OUTPUT,
        "teacher_policy": (
            "send only candidate settings and aggregates from discovery strata of at least "
            "three cases; no held inputs or individual records"
        ),
        "split": "reuse exact discovery/validation/934 confirmation from original joint search",
        "nomination": (
            "per method, seed winners plus six highest discovery fitness pairs; same original "
            "validation gates and tie order; freeze every method champion before confirmation"
        ),
        "random": "sample without replacement, same seed and discovery budget as other methods",
    }
    joint.frozen(OUT / "freeze.json", design)
    return design


class Teacher:
    def __init__(self, ledger, key):
        self.ledger, self.key = ledger, key
        self.log = OUT / "teacher.jsonl"
        self.rows = (
            {row["key"]: row for row in decision_reader.read_rows(self.log)}
            if self.log.exists()
            else {}
        )
        self.failed = False
        with closing(ledger.connect()) as db:
            fees = db.execute(
                "SELECT candidate_hash, actual FROM calls "
                "JOIN optimization_usage USING(id) WHERE run=?",
                (RUN,),
            ).fetchall()
        hashes = {hashlib.sha256(key.encode()).hexdigest() for key in self.rows}
        if hashes != {key for key, _ in fees} or any(actual is None for _, actual in fees):
            raise RuntimeError(
                "Teacher receipts and persisted responses must be reconciled before resuming"
            )

    @staticmethod
    def transport(url, body, credential):
        if (
            url != "https://api.openai.com/v1/responses"
            or body["model"] != campaign.TEACHER
            or body["store"] is not False
            or body["max_output_tokens"] != OUTPUT
        ):
            raise ValueError("Unexpected teacher route")
        return metering.post_json(url, body, credential)

    def reflect(self, method, seed, attempt, parent, feedback, local=None):
        # The feedback object is constructed solely from the discovery cache below.
        user = {
            "method": method,
            "seed": seed,
            "attempt": attempt,
            "parent": parent,
            "allowed_tests": list(TESTS),
            "local_proposal": local,
            "discovery": feedback,
        }
        messages = [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": json.dumps(user, ensure_ascii=True, allow_nan=False)},
        ]
        key = sha(messages)
        if key in self.rows:
            return self.rows[key]["response"]
        if self.failed or len(self.rows) >= MAX_TEACHER_TURNS:
            raise RuntimeError("Frozen teacher turn cap exhausted or prior transport unresolved")
        size = len(json.dumps(messages, ensure_ascii=True).encode())
        if size > MAX_TEACHER_BYTES:
            raise ValueError("Discovery aggregate exceeds frozen byte envelope")
        ceiling = campaign.TEACHER_RATES
        rates = metering.Rates(ceiling.input, ceiling.output, 8 * size + 8192)
        model = metering.MeteredModel(
            role="teacher",
            key=self.key,
            model=campaign.TEACHER,
            rates=rates,
            ledger=self.ledger,
            client=self.transport,
        )
        with metering.trace_scope(f"discovery.{method}.{seed}", candidate=key):
            try:
                response = model(messages, max_output_tokens=OUTPUT).strip()
            except ValueError as exc:
                if not str(exc).startswith("Incomplete teacher response; usage charged"):
                    self.failed = True
                    raise
                response = ""
            except Exception:
                self.failed = True
                raise
        row = {"key": key, "input_bytes": size, "aggregate_request": user, "response": response}
        decision_reader.append(self.log, row)
        self.rows[key] = row
        return response


def aggregate(result, score):
    return {
        "family_utility": result["datasets"],
        "short_cases": result["short"],
        "cases": result["n"],
        "safety": result["safety"],
        "missing": result["missing"],
        "comparison": score,
        "strata": [
            {
                "family": row["dataset"],
                "task": row["task"],
                "utility": round(row["fitness"], 4),
                "n": row["count"],
                "missing": row["missing"],
            }
            for row in result["strata"]
            if row["count"] >= 3
        ],
    }


def search(train, teacher):
    baseline = measure(train, None)
    cache = {}
    candidates = {method: {} for method in METHODS}
    winners = {method: [] for method in METHODS}
    universe = [
        dict(zip(SPACE, values, strict=True)) for values in itertools.product(*SPACE.values())
    ]
    for seed, method in itertools.product(SEEDS, METHODS):

        def evaluate(policy, method=method):
            key = sha(policy)
            if key not in cache:
                result = measure(train, policy)
                cache[key] = (result, joint.comparison(result, baseline))
            result, score = cache[key]
            candidates[method][key] = policy
            return {"fitness": score["fitness"], "strata": result["strata"]}

        def propose(parent, attempt, local=None, method=method, seed=seed):
            response = teacher.reflect(
                method, seed, attempt, parent, aggregate(*cache[sha(parent)]), local
            )
            if method == "gepa":
                return response
            try:
                return json.loads(response)
            except ValueError:
                return None

        if method == "gepa":
            trace = scaled_gepa.search(
                BASE,
                SPACE,
                evaluate,
                attempts=ATTEMPTS,
                seed=seed,
                teacher=lambda feedback: propose(
                    feedback["parent"], feedback["attempt"], feedback["local_proposal"]
                ),
            )
        elif method == "ada":
            trace = scaled_ada.search(
                BASE,
                SPACE,
                evaluate,
                attempts=ATTEMPTS,
                seed=seed,
                teacher=lambda parent, feedback: propose(parent, feedback["iteration"]),
            )
        else:
            sample = [
                BASE,
                *random.Random(seed).sample(
                    [item for item in universe if item != BASE], ATTEMPTS - 1
                ),
            ]
            evaluated = [
                {"candidate": item, "fitness": evaluate(item)["fitness"]} for item in sample
            ]
            best = max(evaluated, key=lambda row: row["fitness"])
            trace = {
                "winner": best["candidate"],
                "winner_fitness": best["fitness"],
                "evaluations": evaluated,
            }
        if teacher.failed:
            raise RuntimeError("Teacher dispatch failed; stored receipts require inspection")
        winners[method].append(trace["winner"])
        campaign.write_json(OUT / f"{method}-{seed}.json", trace)
    nominated = {}
    for method, policies in candidates.items():
        ranked = sorted(
            policies, key=lambda key: (-cache[key][1]["fitness"], sorted(policies[key].items()))
        )
        shortlisted = [*winners[method], *(policies[key] for key in ranked[:6])]
        nominated[method] = {sha(policy): policy for policy in shortlisted}
    return nominated, winners, len(cache)


def discriminate(nominated, validation):
    base = measure(validation, None)
    selection = {}
    for method, options in nominated.items():
        grades = {
            key: joint.comparison(measure(validation, policy), base)
            for key, policy in options.items()
        }
        eligible = [key for key, grade in grades.items() if all(grade["gates"].values())]
        chosen = (
            max(eligible, key=lambda key: grades[key]["savings"])
            if eligible
            else max(grades, key=lambda key: grades[key]["fitness"])
        )
        selection[method] = {
            "selected": options[chosen],
            "promoted": bool(eligible),
            "scores": grades,
            "nominees": options,
            "chosen": grades[chosen],
        }
    best = max(
        METHODS,
        key=lambda method: (
            selection[method]["promoted"],
            selection[method]["chosen"]["savings" if selection[method]["promoted"] else "fitness"],
        ),
    )
    return selection, best


def group_set(phase):
    return {(key.dataset, key.group) for key, _, _ in phase}


def main():
    freeze = freeze_design()
    train = joint.load_phase("discovery")
    socket.getaddrinfo("api.openai.com", 443)
    ledger = open_ledger(sha(freeze), RUN, CAP)
    key = (
        os.environ.get("OPENAI_API_KEY")
        or dotenv_values(SECRET_PATH, interpolate=False)["OPENAI_API_KEY"]
    )
    teacher = Teacher(ledger, key)
    try:
        nominees, winners, unique = search(train, teacher)
    finally:
        campaign.write_json(
            OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )
    validation = joint.load_phase("validation")
    if group_set(train) & group_set(validation):
        raise ValueError("Discovery and validation histories overlap")
    by_method, chosen_method = discriminate(nominees, validation)
    joint.frozen(
        OUT / "selection.json",
        {
            "methods": by_method,
            "chosen_method": chosen_method,
            "training_winners": winners,
            "training_evaluations": unique,
        },
    )
    confirmation = joint.load_phase("confirmation")
    if len(confirmation) != 934 or group_set(confirmation) & (
        group_set(train) | group_set(validation)
    ):
        raise ValueError("Unexpected confirmation roster or history overlap")
    results = {}
    policies = {"large": None, "compact": "all"} | {
        method: by_method[method]["selected"] for method in METHODS
    }
    for phase, cases in (
        ("discovery", train),
        ("validation", validation),
        ("confirmation", confirmation),
    ):
        base = measure(cases, None)
        scores = {arm: measure(cases, settings) for arm, settings in policies.items()}
        old_policy = decision_reader.read(joint.OUT / "selection.json")["challenger"]
        scores["original_challenger"] = joint.measure(cases, old_policy)
        results[phase] = {
            arm: {"score": score, "comparison": joint.comparison(score, base)}
            for arm, score in scores.items()
        }
    campaign.write_json(OUT / "results.json", results)


if __name__ == "__main__":
    main()
