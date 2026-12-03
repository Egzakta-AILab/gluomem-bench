"""Compare 532 matched rows offline, using fixed within-family cluster weights."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from statistics import fmean

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2]))

from gluomem_bench.optimization import campaign, unified_search
from gluomem_bench.optimization.chrono_reader import rows
from gluomem_bench.optimization.decision_reader import grade_answer
from gluomem_bench.optimization.multitask_objective import objective
from gluomem_bench.optimization.scaled_campaign_report import _meter_rows

MIXED = OUT.parent / "mixed"
CONFIRM = MIXED / "confirmation"
CARRY = OUT.parent / "carry"
FRESH = OUT.parent / "fresh"
MAIN_ARMS = ("anchor-4096-short", "anchor-4096-scope")
CONTROLS = ("word_seed", "char_seed")
ARMS = MAIN_ARMS + CONTROLS
FAMILIES = ("locomo", "longmemeval_s_disjoint", "beam_128k", "memoryagentbench", "everyday")
COUNTS = dict(zip(FAMILIES, (112, 112, 112, 112, 84), strict=True))
LABELS = {"locomo": "LoCoMo", "longmemeval_s_disjoint": "LongMemEval-S", "beam_128k": "BEAM 128K", "memoryagentbench": "MemoryAgentBench", "everyday": "Synthetic everyday"}
EPS = 1e-12
DRAWS = 10000
SEED = 20261203


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def value(row):
    x = row["value"]
    if x is not None and (row["status"] != "scored" or not isfinite(x) or not 0 <= x <= 1):
        raise ValueError("Expected a scored utility in the closed unit interval")
    return x


def classify(left, right):
    delta = left - right
    return "W" if delta > EPS else "L" if delta < -EPS else "T"


def tables():
    plan = load(CONFIRM / "plan.json")
    requests = {row["request"]: row for row in plan["requests"]}
    assert len(requests) == plan["unique"] == len(plan["requests"]) == 1064
    grades = rows(CONFIRM / "grades.jsonl")
    if len(grades) != len(requests):
        raise RuntimeError(f"Awaiting complete main confirmation acquisition ({len(grades)}/{len(requests)})")
    grade_map = {row["request"]: row for row in grades}
    assert requests.keys() == grade_map.keys()
    gold = load(FRESH / "holdout-gold.json")
    table = defaultdict(dict)
    money = defaultdict(list)
    for receipt in _meter_rows(campaign.DEFAULT_LEDGER, ("dec03-transfer-mixed-turn-v1",)):
        if receipt["stage"] == "turn.answer" and receipt["case_id"].startswith("confirmation/"):
            money[receipt["candidate_hash"]].append(receipt)
    verified_mixed = Counter()
    for signature, req in requests.items():
        k = unified_search._key(req)
        arm = req["arm"]
        assert arm in MAIN_ARMS and arm not in table[k]
        grade = grade_map[signature]
        settled = [r for r in money[hashlib.sha256(signature.encode()).hexdigest()]
                   if r["actual"] is not None and r["served_model"] == campaign.STUDENT]
        assert len(settled) == 1, (signature, "reader settlement", len(settled))
        assert settled[0]["case_id"] == f"confirmation/{k.dataset}/{k.example}"
        if k.dataset == "everyday" and value(grade) is not None:
            raw = grade["synthetic_answer"]
            label = gold[k.example]
            assert k.task == label["task"] and k.group == label["history"]
            assert int(grade_answer(raw, label)["success"]) == value(grade)
            verified_mixed[arm] += 1
        table[k][arm] = grade | {"bytes": req["bytes"]}

    public = unified_search._public("confirmation")
    assert public.keys() == {k for k in table if k.dataset != "everyday"}
    for k, arms in public.items():
        for arm in CONTROLS:
            table[k][arm] = arms[arm]
    carry_plan = load(CARRY / "plan.json")
    assert carry_plan["source_sha256"] == hash_file(FRESH / "holdout.json")
    assert carry_plan["gold_sha256"] == hash_file(FRESH / "holdout-gold.json")
    fresh_by_control = defaultdict(set)
    for row in rows(CARRY / "fresh-receipts.jsonl"):
        k = unified_search._key(row)
        arm = row["arm"]
        assert arm in CONTROLS and k in table and arm not in table[k]
        assert k.dataset == "everyday" and k.group == gold[k.example]["history"] and k.task == gold[k.example]["task"]
        assert row["status"] == "scored" and row["value"] == float(row["success"])
        assert row["packet_sha256"] == carry_plan["requests"][f"{k.example}/{arm}"]["packet_sha256"]
        table[k][arm] = row
        fresh_by_control[arm].add(k.example)
    assert all(fresh_by_control[arm] == gold.keys() for arm in CONTROLS)
    assert Counter(k.dataset for k in table) == COUNTS
    contract = Counter()
    for k, arms in table.items():
        assert set(arms) == set(ARMS)
        if k.dataset == "everyday":
            assert all(arms[arm]["protocol"] == "action-exact-json-v2" for arm in CONTROLS)
            assert all(arms[arm]["protocol"] == "action-json-v2" for arm in MAIN_ARMS if value(arms[arm]) is not None)
        else:
            contracts = {(r["protocol"], r.get("metric")) for r in arms.values() if value(r) is not None}
            assert len(contracts) <= 1, (k, contracts)
            contract[k.dataset] += bool(contracts)
        for row in arms.values():
            value(row)
    audit = {
        "roster": COUNTS,
        "history_counts": {f: len({k.group for k in table if k.dataset == f}) for f in FAMILIES},
        "public_cases_protocol_metric_consistent_among_scored_rows": dict(contract),
        "synthetic_mixed_grades_rechecked_from_answers": dict(verified_mixed),
        "mixed_signatures_settled_and_matched": len(grade_map),
        "source_sha256": {
            str(p.relative_to(OUT.parent)): hash_file(p)
            for p in (CONFIRM/"plan.json", CONFIRM/"grades.jsonl", CARRY/"plan.json",
                      CARRY/"fresh-receipts.jsonl", FRESH/"holdout.json", FRESH/"holdout-gold.json")
        },
    }
    return table, audit


def pack_cells(rows):
    """Give each task equal mass and each history represented in that task equal mass."""
    cells = defaultdict(lambda: defaultdict(list))
    for case, left, right in rows:
        cells[case.dataset, case.task][case.group].append((left, right))
    packed = defaultdict(list)
    for (family, _), groups in sorted(cells.items()):
        packed[family].append(tuple(
            (group, fmean(a for a, _ in grades), fmean(b for _, b in grades))
            for group, grades in sorted(groups.items())
        ))
    return dict(packed)


def evaluate(cells, weights=None):
    result = {}
    for f, tasks in cells.items():
        left, right = [], []
        for groups in tasks:
            if weights is None:
                left.append(fmean(a for _, a, _ in groups))
                right.append(fmean(b for _, _, b in groups))
                continue
            weight = weights[f]
            total = sum(weight[g] for g, _, _ in groups)
            left.append(sum(a*weight[g] for g, a, _ in groups)/total)
            right.append(sum(b*weight[g] for g, _, b in groups)/total)
        result[f] = (fmean(left), fmean(right))
    macro = (fmean(a for a, _ in result.values()), fmean(b for _, b in result.values()))
    robust = (0.8 * macro[0] + 0.2 * min(a for a, _ in result.values()),
              0.8 * macro[1] + 0.2 * min(b for _, b in result.values()))
    return result | {"family_macro": macro, "robust": robust}


def interval(data):
    quantiles = sorted(data)
    return [quantiles[int((len(quantiles)-1)*p)] for p in (0.025, 0.975)]


def bootstrap(cells, draws):
    """Independent positive Exp(1) weights for each history within each family."""
    groups = {f: sorted({g for task in tasks for g, _, _ in task}) for f, tasks in cells.items()}
    rng = random.Random(SEED)
    exact = evaluate(cells)
    sim = {f: [] for f in exact}
    for _ in range(draws):
        weights = {f: {g: rng.expovariate(1) for g in gs} for f, gs in groups.items()}
        for f, (a, b) in evaluate(cells, weights).items():
            sim[f].append(a-b)
    return {f: {"candidate": a, "control": b, "delta": a-b, "interval_95": interval(sim[f])}
            for f, (a,b) in exact.items()}


def report_pair(table, candidate, control, draws):
    counts = {family: {mode: Counter(W=0,T=0,L=0) for mode in ("missing_as_zero", "complete_pair")}
              for family in FAMILIES}
    filters = {"missing_as_zero": [], "complete_pair": []}
    missing = defaultdict(Counter)
    for k, arms in table.items():
        a,b = value(arms[candidate]), value(arms[control])
        aa,bb = a or 0, b or 0
        counts[k.dataset]["missing_as_zero"][classify(aa,bb)] += 1
        filters["missing_as_zero"].append((k,aa,bb))
        missing[k.dataset].update({"candidate": a is None, "control": b is None, "either": a is None or b is None, "both": a is None and b is None})
        if a is None or b is None:
            continue
        filters["complete_pair"].append((k,a,b))
        counts[k.dataset]["complete_pair"][classify(a,b)] += 1
    counts["all"] = {
        mode: {outcome: sum(r[mode][outcome] for r in counts.values()) for outcome in ("W", "T", "L")}
        for mode in filters
    }
    weighted = {}
    for mode, triples in filters.items():
        cells = pack_cells(triples)
        weighted[mode] = bootstrap(cells,draws)
        if mode == "missing_as_zero":
            for idx,arm in enumerate((candidate,control)):
                exact = objective(tuple(table), {k: rows[arm] for k, rows in table.items()})
                for f,v in exact["datasets"].items():
                    assert abs(v - evaluate(cells)[f][idx]) < EPS
    return {"win_tie_loss": counts, "missing": missing, "weighted": weighted}


def pct(x):
    return f"{100*x:+.2f}"


def wtl(record):
    return "/".join(str(record.get(key,0)) for key in ("W","T","L"))


def markdown(result):
    lines = [
        "# Matched confirmation against archived word and character controls",
        "",
        "Both mixed reader configurations use the same frozen 4 KiB unexpanded turn ranker. The comparison joins by family, task, history and example. Each arm covers the exact same 532 cases, including 448 previously used public questions and 84 new synthetic questions. These are matched archival controls, so the comparison does not control for provider timing or independently rerun the historical readers and judges.",
        "",
        "Wins, ties and losses use native normalized utility, including partial scores. Missing-as-zero follows the existing objective. Complete pairs exclude rows with a missing grade on either side. The uncertainty intervals use 10,000 paired Bayesian bootstrap draws at the history level within each family. A history shares its weight across tasks and arms. Scores average histories within tasks, tasks within families and families equally. Robust utility weights family macro at 80% and the weakest family at 20%. Intervals are descriptive, conditional on this roster and these adjudications, with no correction for multiple comparisons.",
        "",
        "The audit matched public protocol and metric names wherever multiple graded rows were available, and regraded every scored mixed synthetic action from its saved text with the same exact-JSON V2 checker. The archived synthetic responses are represented by their recorded V2 receipts. Ties compare utility scores. The panel contains two LoCoMo histories, 110 LongMemEval-S histories, eight BEAM histories, four MemoryAgentBench histories, and 12 synthetic histories.",
        "",
    ]
    for name,pair in result["pairs"].items():
        candidate,control = name.split(" vs ")
        lines += [
            f"## {candidate} vs {control}", "",
            "| Family | W/T/L, missing earns zero | W/T/L, complete pairs | Missing candidate/control | Weighted delta, pp [95% interval] | Complete-pair delta, pp [95% interval] |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for f in (*FAMILIES,"all"):
            wc = pair["win_tie_loss"][f]
            missing = pair["missing"].get(f)
            if missing is None:
                missing = {a:sum(v[a] for v in pair["missing"].values()) for a in ("candidate","control")}
            weighted_key = "family_macro" if f=="all" else f
            def delta(mode):
                r = pair["weighted"][mode][weighted_key]
                return pct(r["delta"])+" ["+", ".join(map(pct,r["interval_95"]))+"]"
            lines.append(f"| {LABELS.get(f,'Overall (family macro)')} | {wtl(wc['missing_as_zero'])} | {wtl(wc['complete_pair'])} | {missing['candidate']}/{missing['control']} | {delta('missing_as_zero')} | {delta('complete_pair')} |")
        weighted = pair["weighted"]["missing_as_zero"]["robust"]
        lines += [
            "",
            f"Robust utility difference with missing grades scored zero was {pct(weighted['delta'])} pp [{', '.join(map(pct,weighted['interval_95']))}].",
            "",
        ]
    lines += ["[Machine-readable results](results.json) · [Case-level join](pairs.csv) · [Reproduction script](analyze.py)",""]
    (OUT / "README.md").write_text("\n".join(lines),encoding="utf-8",newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check receipt completeness and rosters only")
    options = parser.parse_args()
    table, audit = tables()
    if options.check:
        print(json.dumps(audit,indent=2))
        return
    result = {
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
        "audit": audit,
        "pairs": {f"{a} vs {b}": report_pair(table,a,b,DRAWS) for a in MAIN_ARMS for b in CONTROLS},
    }
    campaign.write_json(OUT / "results.json", result)
    with (OUT / "pairs.csv").open("w",encoding="utf-8",newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["dataset", "task", "group", "example", *ARMS, *(f"{arm}_status" for arm in ARMS)]
        )
        writer.writeheader()
        for k,arms in sorted(table.items(),key=lambda item: tuple(asdict(item[0]).values())):
            writer.writerow(
                asdict(k)
                | {arm: value(row) for arm, row in arms.items()}
                | {f"{arm}_status": row["status"] for arm, row in arms.items()}
            )
    markdown(result)
    print(json.dumps({name: {"W/T/L":pair["win_tie_loss"]["all"], "weighted":pair["weighted"]["missing_as_zero"]["family_macro"], "robust":pair["weighted"]["missing_as_zero"]["robust"]} for name,pair in result["pairs"].items()},indent=2))


if __name__ == "__main__":
    main()

