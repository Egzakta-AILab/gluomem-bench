"""Reconcile paired experimental panels. Publish counts and metrics without private source text."""

import csv
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
from v7_broad_gate import digest, read

ROOT = Path(__file__).resolve().parents[3]
PRIVATE = ROOT / "tmp/v7-broad"
RUN = ROOT / "gluomem-bench/autoresearch/loop-261205-broad"
INPUTS = (
    "belebele",
    "xquad",
    "hotpot",
    "cached",
    "public",
    "actions",
    "extra",
    "behavior",
    "controls-packets-v2",
    "controls-packets-mab",
    "controls-packets-beam500K",
    "controls-packets-beam1M",
    "controls-packets-beam10M",
)
ARMS = ("one", "two", "wide", "route")


def interval(rows, metric):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r["arms"]["route"][metric] - r["arms"]["wide"][metric])
    if len(groups) < 2:
        return None
    counts = np.asarray([(sum(v), len(v)) for v in groups.values()])
    rng = np.random.default_rng(85603)
    draws = []
    for _ in range(100):
        samples = counts[rng.integers(len(counts), size=(25, len(counts)))].sum(axis=1)
        draws.extend(samples[:, 0] / samples[:, 1])
    return [round(float(x) * 100, 3) for x in np.quantile(draws, [0.025, 0.975])]


def summary(rows, ci=True):
    labeled = [r for r in rows if all(r["arms"][a]["hit"] is not None for a in ARMS)]
    answers = [r for r in rows if "correct" in r["arms"]["one"] or "native" in r["arms"]["one"]]
    binary_answers = [r for r in answers if "correct" in r["arms"]["one"]]
    result = dict(
        n=len(rows),
        groups=len({r["group"] for r in rows}),
        support_n=len(labeled),
        answer_n=len(answers),
        narrow=sum(r["route"] == "one" for r in rows),
        fallback=sum(r["gate_fallback"] for r in rows),
        arms={},
    )
    for a in ARMS:
        result["arms"][a] = s = dict(
            hits=sum(r["arms"][a]["hit"] for r in labeled),
            bytes=round(fmean(r["arms"][a]["bytes"] for r in rows), 2),
        )
        if answers:
            s.update(
                input=round(fmean(r["arms"][a]["input"] for r in answers), 2),
                system_input=round(
                    fmean(
                        r["arms"][a]["input"] + (r["gate_input"] if a == "route" else 0)
                        for r in answers
                    ),
                    2,
                ),
                output=round(
                    fmean(
                        r["arms"][a]["output"] + (r["gate_output"] if a == "route" else 0)
                        for r in answers
                    ),
                    2,
                ),
            )
            if binary_answers:
                s["correct"] = sum(r["arms"][a]["correct"] for r in binary_answers)
        for metric in ("recall", "unsafe", "exposed", "f1", "rouge_l", "calls"):
            values = [r["arms"][a][metric] for r in rows if r["arms"][a].get(metric) is not None]
            if values:
                s[metric] = round(fmean(values), 6)
    if ci:
        if labeled:
            result["support_delta_95pp"] = interval(labeled, "hit")
        if binary_answers:
            result["answer_delta_95pp"] = interval(binary_answers, "correct")
    if any("native" in r for r in rows):
        result["prior_sdk"] = dict(
            hits=sum(r["native"]["hit"] for r in rows),
            bytes=round(fmean(r["native"]["bytes"] for r in rows), 2),
        )
    return result


def normalized(s):
    return " " + " ".join(re.findall(r"\w+", s.casefold())) + " "


def reconcile():
    gates = {}
    for path in sorted(PRIVATE.glob("*-gates.jsonl")):
        for g in read(path):
            if g["qid"] in gates and gates[g["qid"]]["choice"] != g["choice"]:
                raise ValueError("Conflicting decisions for identical text")
            gates.setdefault(g["qid"], g)
    answers = {}
    panels = {
        "choices": 2561,
        "field-answers": 299,
        "hotpot-answers": 256,
        "mab-answers": 352,
        "open-answers": 384,
    }
    for name, expected in panels.items():
        panel_answers = list(read(PRIVATE / f"{name}.jsonl"))
        if len(panel_answers) != expected:
            raise ValueError(f"Incomplete reader file {name}: {len(panel_answers)}/{expected}")
        for r in panel_answers:
            key = r["family"], r["id"]
            if key in answers:
                raise ValueError("Duplicated reader row")
            answers[key] = r["arms"]
    # Only the two judge-dependent sources failed the initial scorer-format check.
    # Keep their identities and all three packets fixed on the context/format retry.
    failed = {
        key
        for key, arms in answers.items()
        if key[0] == "MemoryAgentBench" and any(v.get("native") is None for v in arms.values())
    }
    retries = list(read(PRIVATE / "mab-judge-retry.jsonl"))
    if len(retries) != 32 or {(r["family"], r["id"]) for r in retries} != failed:
        raise ValueError("Judge retry does not match the 32 initial incomplete comparisons")
    for r in retries:
        key = r["family"], r["id"]
        for arm, v in r["arms"].items():
            if v["metric"] != answers[key][arm]["metric"] or not v["metric"].startswith("llm_"):
                raise ValueError("Unexpected metric on local judge retry")
        answers[key] = r["arms"]
    allrows = []
    keys = set()
    for panel in INPUTS:
        for r in read(PRIVATE / (panel + ".jsonl.gz")):
            key = r["family"], r["id"]
            if key in keys:
                raise ValueError(f"Duplicate paired key {key}")
            keys.add(key)
            gate = gates[digest(r["question"])]
            choice = "one" if gate["choice"] == "1" else "wide"
            arms = r["arms"]
            if panel in ("controls-packets-mab", "controls-packets-v2"):
                # Share the 2,048-byte packet budget across all k selected witnesses
                # so wide (k=4) does not starve witnesses 3 and 4 behind 1,023-byte prefixes.
                refs = [n for v in r["gold"] if isinstance(v, str) and (n := normalized(v)).strip()]
                for a, k in (("one", 1), ("two", 2), ("wide", 4)):
                    selected = r["witnesses"][:k]
                    slot = (2048 - max(0, len(selected) - 1)) // max(1, len(selected))
                    pieces = []
                    for w in selected:
                        text = w["text"].encode()[:slot].decode(errors="ignore")
                        if text:
                            pieces.append(text)
                    arms[a] = dict(
                        bytes=len("\n".join(pieces).encode()),
                        hit=any(ref in normalized(t) for t in pieces for ref in refs)
                        if refs
                        else None,
                    )
            if panel.startswith("controls-packets-beam"):
                for m in arms.values():
                    m["hit"] = m["complete"]
            if key in answers:
                for a, m in answers[key].items():
                    arms[a].update(m)
            elif "packets" in r:
                raise ValueError(f"Missing reader comparison for {key}")
            arms["route"] = dict(arms[choice])
            row = dict(
                family=key[0],
                id=digest(str(key[1])),
                group=digest(str(r["group"])),
                task=r.get("subfamily", r["task"]),
                detail=r["task"],
                qid=digest(r["question"]),
                route=choice,
                gate_input=gate["input"],
                gate_output=gate["output"],
                gate_elapsed_ms=gate["ms"],
                gate_fallback=bool(gate.get("fallback")),
                arms=arms,
            )
            if "native" in r:
                row["native"] = r["native"]
            # Descriptive only, after the packet and routing decision are fixed.
            if key[0] in ("locomo_8", "locomo_remaining", "longmemeval_s"):
                opener = re.match(
                    r"\s*(how many|how much|how long|how often|who|whom|whose|"
                    r"what|where|when|why|which|how)\b",
                    r["question"],
                    re.IGNORECASE,
                )
                row["english_opener"] = opener[1].lower() if opener else "other"
            allrows.append(row)
    assert set(answers) <= keys
    assert len(keys) == 32104
    return allrows


def main():
    rows = reconcile()
    families = defaultdict(list)
    for row in rows:
        families[row["family"]].append(row)
    scores = {k: summary(v) for k, v in families.items()}
    unique_gates = {r["qid"]: r for r in rows}
    timed = [
        r["gate_elapsed_ms"] for r in unique_gates.values() if r["gate_elapsed_ms"] is not None
    ]
    by_task = {}
    by_opener = {}
    for family, cohort in families.items():
        tasks = defaultdict(list)
        openers = defaultdict(list)
        for r in cohort:
            tasks[r["task"]].append(r)
            if "english_opener" in r:
                openers[r["english_opener"]].append(r)
        by_task[family] = {k: summary(v, False) for k, v in tasks.items()}
        if openers:
            by_opener[family] = {k: summary(v, False) for k, v in sorted(openers.items())}
    mab = defaultdict(list)
    for r in families["MemoryAgentBench"]:
        if "metric" in r["arms"]["one"]:
            mab[r["detail"]].append(r)
    native = {}
    for task, group in mab.items():
        common = [r for r in group if all(r["arms"][a].get("native") is not None for a in ARMS)]
        native[task] = dict(
            n=len(group),
            paired=len(common),
            metric=group[0]["arms"]["one"]["metric"],
            means={
                a: round(fmean(r["arms"][a]["native"] for r in common), 4) if common else None
                for a in ARMS
            },
        )
    summary_path = RUN / "results.json"
    summary_path.write_text(
        json.dumps(
            dict(
                rows=len(rows),
                unique_questions=len({r["qid"] for r in rows}),
                routing_calls=dict(
                    timed=len(timed),
                    context_rejected=len(unique_gates) - len(timed),
                    median_ms=round(float(np.median(timed)), 2),
                    p95_ms=round(float(np.quantile(timed, 0.95)), 2),
                    observed_at_concurrency=8,
                ),
                families=scores,
                by_task=by_task,
                by_english_question_opener=by_opener,
                mab_native=native,
                mab_judge_retry=dict(
                    initially_incomplete=32,
                    repeat_cases=32,
                    model="local-qwen2.5-1.5b-q4",
                    change="16384-token context and scorer-format grammar",
                    paired_after=sum(
                        v["paired"] for v in native.values() if v["metric"].startswith("llm_")
                    ),
                ),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    with gzip.GzipFile(filename=str(RUN / "receipts.jsonl.gz"), mode="wb", mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, separators=(",", ":")) + "\n").encode("utf8"))
    with (RUN / "loop-results.tsv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(
            [
                "family",
                "rows",
                "labeled",
                "wide_hits",
                "candidate_hits",
                "narrow_route",
                "answer_n",
                "wide_answers",
                "candidate_answers",
            ]
        )
        for family, s in scores.items():
            w = s["arms"]["wide"]
            c = s["arms"]["route"]
            writer.writerow(
                [
                    family,
                    s["n"],
                    s["support_n"],
                    w["hits"],
                    c["hits"],
                    s["narrow"],
                    s["answer_n"],
                    w.get("correct"),
                    c.get("correct"),
                ]
            )
    print(len(rows), len(scores), "panels", flush=True)


if __name__ == "__main__":
    main()
