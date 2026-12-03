"""Offline train/validation search and separately invoked confirmation."""
import argparse
import hashlib
import itertools
import random
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

from . import campaign, scaled_ada, scaled_gepa, scaled_rank as rank, turn_policy_trial as trial
from .combine_routing import (
    BASE, CHAR, CHAR_POLICY, RULES, SPACE, TURN, WORD,
    choose, guard_allows, packet_signals, query_signals, route_packet,
)
from .multitask_live import digest, key
from .multitask_objective import objective
from .scaled_campaign_report import _meter_rows
from .scaled_panels import build_panels
from .unified_search import ABSTENTION_TASKS, _key, _public, _receipt_totals, load_phase, public_manifest
from .unified_search_actions import OUTPUT, chronology, read, rows

OUT = trial.BENCH / "autoresearch/combine-261203/routing"
SEEDS = (42, 187, 10943)
ATTEMPTS = 24
EPS = 1e-12
FLOOR = 0.05
COST_CAP = 1.10
SAFETY = ("unsafe_fills", "stale_or_withdrawn_output", "false_abstentions")


def code_sha():
    return hashlib.sha256(b"".join(
        Path(__file__).with_name(name).read_bytes()
        for name in ("combine_routing.py", "combine_routing_study.py")
    )).hexdigest()


def cases_for(phases):
    panels = build_panels(trial.ROOTS, trial.BENCH)[1:4]
    cases = {}
    for phase, panel in zip(("discovery", "validation", "confirmation"), panels, strict=True):
        if phase not in phases:
            continue
        folder = trial.FRESH if phase == "confirmation" else trial.OLDER
        stem = "train" if phase == "discovery" else "holdout"
        cases[phase] = {key(c): c for c in (*panel, *chronology(folder / f"{stem}.json"))}
    return cases


def controls(phase):
    if phase != "confirmation":
        return load_phase(phase, OUTPUT)
    table = _public(phase)
    carry = trial.OUT.parent / "carry"
    plan = read(carry / "plan.json")
    assert hashlib.sha256((trial.FRESH / "holdout.json").read_bytes()).hexdigest() == plan["source_sha256"]
    receipts = defaultdict(list)
    for fee in _meter_rows(campaign.DEFAULT_LEDGER, (plan["ledger_run"],)):
        if fee["stage"].startswith("unified.answer.") and fee["status"] != "pre_dispatch_dns_failure":
            receipts[fee["case_id"].rsplit("/", 1)[-1], fee["stage"].removeprefix("unified.answer.")].append(fee)
    for row in rows(carry / "fresh-receipts.jsonl"):
        case, arm = _key(row), row["arm"]
        assert arm not in table[case]
        assert row["packet_sha256"] == plan["requests"][f"{case.example}/{arm}"]["packet_sha256"]
        fees = receipts[case.example, arm]
        assert any(f["actual"] is not None and f["served_model"] == campaign.STUDENT for f in fees)
        table[case][arm] = row | _receipt_totals(fees)
    return table


def outcomes(phase):
    folder = trial.OUT / phase
    plan = read(folder / "plan.json")
    grades = {r["request"]: r for r in rows(folder / "grades.jsonl")}
    fees = defaultdict(list)
    for fee in _meter_rows(campaign.DEFAULT_LEDGER, (trial.RUN,)):
        if fee["stage"] == "turn.answer" and fee["case_id"].startswith(phase + "/"):
            fees[fee["candidate_hash"]].append(fee)
    table = {}
    for item in plan["requests"]:
        if item["arm"] != TURN:
            continue
        case = _key(item)
        sig = item["request"]
        assert case not in table
        charged = fees[hashlib.sha256(sig.encode()).hexdigest()]
        assert any(
            f["actual"] is not None and f["served_model"] == campaign.STUDENT
            and f["case_id"] == f"{phase}/{case.dataset}/{case.example}"
            for f in charged
        )
        table[case] = (item | grades[sig] | _receipt_totals(charged))
    return table


def phase_data(phase, cases):
    turn_rows, control_rows = outcomes(phase), controls(phase)
    kept = [k for k in turn_rows if {CHAR, WORD} <= control_rows.get(k, {}).keys()]
    groups = defaultdict(list)
    table, signals = {}, {}
    for k in kept:
        table[k] = {TURN: turn_rows[k], **{a: control_rows[k][a] for a in (CHAR, WORD)}}
        protocols = {
            (r["protocol"], r.get("metric")) for r in table[k].values() if r.get("value") is not None
        }
        if k.dataset == "everyday":
            assert {proto for proto, _ in protocols} <= {"action-json-v2", "action-exact-json-v1", "action-exact-json-v2"}, protocols
            table[k] = {a: r | {"protocol": "action-v2"} for a, r in table[k].items()}
        else:
            assert len(protocols) <= 1, (k, protocols)
        groups[id(cases[k].units)].append(k)

    assert public_manifest()["rank_policies"]["gepa"] == CHAR_POLICY
    for members in groups.values():
        units = cases[members[0]].units
        source = "\n".join(trial.dated(unit) for unit in units)
        index = trial.TurnIndex(source)
        history = rank._History.build(rank._dated(units))
        queries = tuple(dict.fromkeys(cases[k].query for k in members))
        ranking = rank._rank_group(history, queries, ("word", "char"))
        for k in members:
            query = cases[k].query
            packets = {
                TURN: index.packet(query, expand=False, max_bytes=4096),
                CHAR: rank._pack(history, (ranking[query]["char"],), CHAR_POLICY).text,
                WORD: rank._pack(history, (ranking[query]["word"],), rank.BASE).text,
            }
            for arm, packet in packets.items():
                r = table[k][arm]
                assert len(packet.encode()) <= 4096
                if arm == TURN:
                    assert trial.sha(packet) == r["packet_sha"] and len(packet.encode()) == r["bytes"], k
                else:
                    assert digest(packet) == r["packet_sha256"], (k, arm)
            terms, query_information = query_signals(query)
            signals[k] = query_information | packet_signals(terms, {a: packets[a] for a in (TURN, CHAR)})
    coverage = {
        "mixed_turn_roster": dict(Counter(k.dataset for k in turn_rows)),
        "joint": dict(Counter(k.dataset for k in kept)),
        "joint_histories": dict(Counter(d for d, _ in {(k.dataset, k.group) for k in kept})),
        "unmatched": [asdict(k) for k in turn_rows.keys() - table.keys()],
    }
    print(phase, coverage["joint"], flush=True)
    return table, signals, coverage


def score(table, signals, *, policy=None, fixed=CHAR):
    arms = {k: choose(policy, signals[k]) if policy is not None else fixed for k in table}
    grades = {k: table[k][arm] for k, arm in arms.items()}
    o = objective(tuple(table), grades)
    o["robust"] = 0.80 * o["fitness"] + 0.20 * o["worst_dataset"]
    o["turn_switches"] = sum(arm == TURN for arm in arms.values())
    o["per_family_turn_switches"] = dict(Counter(k.dataset for k, arm in arms.items() if arm == TURN))
    o["pair_outcomes"] = dict(Counter(
        "ungraded" if grades[k]["value"] is None or table[k][CHAR]["value"] is None
        else "gain" if grades[k]["value"] > table[k][CHAR]["value"]
        else "loss" if grades[k]["value"] < table[k][CHAR]["value"] else "tie" for k in table
    ))
    o["serving"] = {
        name: sum(g[name] for g in grades.values())
        for name in ("tokens", "actual_microusd", "unsettled_holds_microusd", "calls")
    }
    o["safety"] = {
        name: sum(g.get("diagnostics", g).get(name, 0) for g in grades.values()) for name in SAFETY
    }
    o["extra_packet_builds"] = 0
    if policy is not None:
        signal, _ = RULES[policy["signal"]]
        for k, arm in arms.items():
            if guard_allows(policy["guard"], signals[k]):
                o["extra_packet_builds"] += (
                    signal in ("coverage_diff", "reverse_coverage_diff", "disagreement")
                    or signal.startswith("turn_") and arm == CHAR
                    or signal.startswith("char_") and arm == TURN
                )
    return o


def compare(result, baseline):
    task_baseline = {(s["dataset"], s["task"]): s["fitness"] for s in baseline["strata"]}
    task_delta = [
        s | {"delta": s["fitness"] - task_baseline[s["dataset"], s["task"]]}
        for s in result["strata"] if s["task"] in ABSTENTION_TASKS
    ]
    family_delta = {k: v - baseline["datasets"][k] for k, v in result["datasets"].items()}
    return {
        "robust_delta": result["robust"] - baseline["robust"],
        "family_delta": family_delta, "abstention_delta": task_delta,
        "gates": {
            "improves_robust": result["robust"] > baseline["robust"] + EPS,
            "family_floor": min(family_delta.values()) >= -FLOOR - EPS,
            "abstention_floor": all(s["delta"] >= -FLOOR - EPS for s in task_delta),
            "reader_cost_cap": all(
                result["serving"][key] <= COST_CAP * baseline["serving"][key]
                for key in ("tokens", "actual_microusd")
            ),
            "complete": result["missing"] <= baseline["missing"],
            "synthetic_safety": all(result["safety"][k] <= baseline["safety"][k] for k in SAFETY),
        },
    }


def training_objective(result, baseline):
    comparison = compare(result, baseline)
    penalties = sum(max(0, -FLOOR - d) for d in comparison["family_delta"].values())
    penalties += sum(max(0, -FLOOR - s["delta"]) for s in comparison["abstention_delta"])
    penalties += sum(
        max(0, result["serving"][k] / max(1, baseline["serving"][k]) - COST_CAP)
        for k in ("tokens", "actual_microusd")
    )
    penalties += 0.02 * sum(
        max(0, result["safety"][k] - baseline["safety"][k]) for k in SAFETY
    )
    penalties += 0.01 * max(0, result["missing"] - baseline["missing"])
    return max(0.0, result["robust"] - 0.25 * penalties - 0.01 * result["extra_packet_builds"] / sum(
        s["count"] for s in result["strata"]
    ))


def random_search(evaluate, seed):
    candidates = [dict(zip(SPACE, values, strict=True)) for values in itertools.product(*SPACE.values())]
    candidates.remove(BASE)
    policies = [BASE, *random.Random(seed).sample(candidates, ATTEMPTS - 1)]
    trials = [{"candidate": p, **evaluate(p)} for p in policies]
    top = max(trials, key=lambda r: r["fitness"])
    return {"method": "random", "seed": seed, "winner": top["candidate"],
            "winner_fitness": top["fitness"], "training_candidates": trials}


def search():
    start = perf_counter_ns()
    phases = cases_for(("discovery", "validation"))
    train, ts, tc = phase_data("discovery", phases["discovery"])
    validation, vs, vc = phase_data("validation", phases["validation"])
    train_base = score(train, ts)
    validation_base = score(validation, vs)

    def evaluate(policy):
        r = score(train, ts, policy=policy)
        return {"fitness": training_objective(r, train_base), "strata": r["strata"]}

    results, nominated = [], {}
    for seed in SEEDS:
        for method in ("gepa", "adaevolve", "random"):
            tick = perf_counter_ns()
            if method == "random":
                result = random_search(evaluate, seed)
            else:
                engine = scaled_gepa if method == "gepa" else scaled_ada
                result = engine.search(BASE, SPACE, evaluate, attempts=ATTEMPTS, seed=seed)
            elapsed = (perf_counter_ns() - tick) / 1e9
            results.append(result | {"search_seconds": elapsed})
            policy = result["winner"]
            nominated.setdefault(tuple(policy[k] for k in SPACE), policy)
            print(method, seed, policy, result["winner_fitness"], flush=True)
    validated = []
    for p in nominated.values():
        d = score(validation, vs, policy=p)
        validated.append({"policy": p, "result": d, **compare(d, validation_base)})
    ordered = sorted(validated, key=lambda r: (
        -r["result"]["robust"], r["result"]["extra_packet_builds"],
        r["result"]["serving"]["tokens"], tuple(r["policy"][k] for k in SPACE),
    ))
    eligible = next((r for r in ordered if all(r["gates"].values())), None)
    exploratory = next((v for v in ordered if v["result"]["turn_switches"]), None)
    selection = {
        "implementation_sha256": code_sha(),
        "runtime_sha256": hashlib.sha256(Path(__file__).with_name("combine_routing.py").read_bytes()).hexdigest(),
        "selected": eligible["policy"] if eligible else BASE,
        "exploratory": exploratory["policy"] if exploratory else None,
        "eligible": eligible is not None,
        "confirmation_replay": "Frozen after discovery and validation; confirmation case outcomes reused from prior studies.",
    }
    trial.frozen(OUT / "freeze.json", selection)
    campaign.write_json(OUT / "search.json", {
        "coverage": {"discovery": tc, "validation": vc}, "search_seconds": (perf_counter_ns() - start) / 1e9,
        "seeds": SEEDS, "attempts": ATTEMPTS, "search": results, "validation": ordered,
        "fixed": {phase: {a: score(table, sig, fixed=a) for a in (CHAR, TURN, WORD)}
                  for phase, table, sig in (("discovery", train, ts), ("validation", validation, vs))},
    })


def confirm():
    selection = read(OUT / "freeze.json")
    assert selection["runtime_sha256"] == hashlib.sha256(Path(__file__).with_name("combine_routing.py").read_bytes()).hexdigest()
    cases = cases_for(("confirmation",))["confirmation"]
    table, signals, coverage = phase_data("confirmation", cases)
    base = score(table, signals)
    fixed = {a: score(table, signals, fixed=a) for a in (CHAR, TURN, WORD)}
    results = {}
    for name in ("selected", "exploratory"):
        p = selection[name]
        if p is not None:
            r = score(table, signals, policy=p)
            results[name] = {"policy": p, "result": r, **compare(r, base)}
            results[name]["verified_runtime_packet"] = verify_runtime(p, cases, table, signals)
    findings = {
        "coverage": coverage, "fixed": {a: {"result": r, **compare(r, base)} for a, r in fixed.items()},
        "policies": results, "runtime_256kib": benchmark(selection, cases, table),
    }
    campaign.write_json(OUT / "confirmation.json", findings)


def verify_runtime(policy, cases, table, signals):
    sample = {}
    for k in table:
        arm = choose(policy, signals[k])
        sample.setdefault((k.dataset, arm), k)
    for k in sample.values():
        c = cases[k]
        arm, packet, builds = route_packet(policy, c.query, c.units)
        assert arm == choose(policy, signals[k])
        want = table[k][arm]
        if arm == TURN:
            assert trial.sha(packet) == want["packet_sha"]
        else:
            assert digest(packet) == want["packet_sha256"]
        assert len(packet.encode()) <= 4096 and 1 <= builds <= 2
    return len(sample)


def capped_history(units):
    target = 256 * 1024
    remain = target
    output = []
    for i, unit in enumerate(itertools.cycle(units)):
        prefix_size = len(trial.dated(replace(unit, text="")).encode())
        content = unit.text.encode()
        room = remain - prefix_size
        if room <= 0:
            output[-1] = replace(output[-1], text=output[-1].text + " " * (remain + 1))
            break
        if len(content) >= room - 1:
            cropped = content[:room].decode(errors="ignore")
            text = cropped + " " * (room - len(cropped.encode()))
            output.append(replace(unit, id=f"runtime-{i}", text=text))
            break
        output.append(replace(unit, id=f"runtime-{i}", text=unit.text))
        remain -= prefix_size + len(content) + 1
    source = "\n".join(trial.dated(u) for u in output)
    assert len(source.encode()) == target
    return tuple(output), source


def benchmark(selection, cases, table):
    examples = {}
    for k in table:
        if k.dataset == "everyday":
            continue
        examples.setdefault(k.dataset, cases[k])
    policies = {
        "always_char": BASE,
        "always_turn": BASE | {"direction": "low"},
        **{label: selection[label] for label in ("selected", "exploratory") if selection[label] is not None},
    }
    data = {}
    for family, c in examples.items():
        units, source = capped_history(c.units)
        start = perf_counter_ns()
        index = trial.TurnIndex(source)
        index_ms = (perf_counter_ns() - start) / 1e6
        data[family] = {"source_bytes": len(source.encode()), "units": len(units), "turn_index_ms": index_ms}
        for label, p in policies.items():
            mode_reports = {}
            for mode in ("prebuilt_turn", "cold"):
                times = []
                for _ in range(11):
                    start = perf_counter_ns()
                    arm, packet, builds = route_packet(p, c.query, units,
                                                      turn_index=index if mode == "prebuilt_turn" else None)
                    times.append((perf_counter_ns() - start) / 1e6)
                    assert len(packet.encode()) <= 4096
                mode_reports[mode] = {
                    "p50_ms": median(times), "p95_ms": quantiles(times, n=20, method="inclusive")[-1],
                    "packet_bytes": len(packet.encode()), "packet_builds": builds, "arm": arm,
                }
            data[family][label] = mode_reports
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("search", "confirm"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out.resolve()
    (search if args.stage == "search" else confirm)()



