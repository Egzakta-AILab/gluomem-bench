"""Generate redacted integrity and native-score receipts for archived product runs."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .multitask_contrast import paired_report
from .multitask_objective import TaskKey
from .multitask_outcomes import QuestionOutcome, load_outcomes

MODEL = "deepseek/deepseek-v4.1-flash-1017"


def _read(path):
    return json.loads(path.read_bytes())


def _lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _evidence(root, paths):
    return {path.relative_to(root).as_posix(): _sha(path) for path in sorted(set(paths))}


def _check_calls(path, count):
    calls = _lines(path)
    roles = {r["call"]: r["task"] for r in calls if r["status"] == "started"}
    receipt = [
        r for r in calls if r["status"] == "returned" and roles[r["call"]] in {"reader", "judge"}
    ]
    if Counter(roles[r["call"]] for r in receipt) != {"reader": count, "judge": count} or {
        r["model"] for r in receipt
    } != {MODEL}:
        raise ValueError(f"Reader/judge deployment or coverage mismatch: {path}")


def _identity(rows):
    return {
        (r.benchmark, r.task_type, r.history_id, r.example_id, r.metric, r.protocol) for r in rows
    }


def _summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.benchmark, row.task_type, row.metric, row.protocol].append(row)
    result = []
    for (dataset, task, metric, protocol), group in sorted(grouped.items()):
        values = [r.value for r in group if r.value is not None]
        result.append(
            dict(
                dataset=dataset,
                task=task,
                metric=metric,
                protocol=protocol,
                planned=len(group),
                statuses=dict(Counter(r.status for r in group)),
                histories=len({r.history_id for r in group}),
                scored_histories=len({r.history_id for r in group if r.value is not None}),
                score_sum=sum(values),
                mean=fmean(values) if values else None,
            )
        )
    return result


def _contrast(primary, control):
    if len(primary) != len(control) or _identity(primary) != _identity(control):
        raise ValueError("Control does not match native protocol and frozen question roster")

    def index(rows):
        return {
            TaskKey(r.benchmark, r.task_type, r.history_id, r.example_id): {
                "metric": r.metric,
                "protocol": r.protocol,
                "status": r.status,
                "value": r.value,
            }
            for r in rows
        }

    base, alternative = index(primary), index(control)
    return paired_report(tuple(base), base, alternative)["tasks"]


def _binary(benchmark, qid, history, task, system, protocol, result):
    value = result.get("score")
    if result["status"] != "scored" or type(value) is not int or value not in (0, 1):
        raise ValueError("Complete matched product archive requires its binary native verdict")
    metric = "semantic_judge_accuracy" if benchmark == "locomo" else "llm_judge_accuracy"
    return QuestionOutcome(
        benchmark,
        qid,
        None,
        history,
        task,
        system,
        metric,
        float(value),
        "scored",
        protocol,
        "",
    )


def _locomo(root):
    comparison = root / "native-comparison"
    script = comparison / "locomo.py"
    rows, files = {}, [script]
    for system in ("gluomem", "mem0", "cognee"):
        label = "locomo-human" if system == "gluomem" else "locomo"
        leaf = comparison / system / "conv-47" / label
        plan, qa, calls = (leaf / n for n in ("result.json", "qa.jsonl", "calls.jsonl"))
        files.extend((plan, qa, calls))
        header = _read(plan)
        if (
            header["status"] != "complete"
            or header["system"] != system
            or header["id"] != "conv-47"
        ):
            raise ValueError("Unexpected LoCoMo product leaf")
        source = root / "data" / "locomo10.json"
        if _sha(source) != header["dataset_sha256"]:
            raise ValueError("LoCoMo product source hash drift")
        records = _lines(qa)
        frozen = {
            f"conv-47:qa:{i}"
            for c in _read(source)
            if c["sample_id"] == "conv-47"
            for i, q in enumerate(c["qa"])
            if int(q["category"]) != 5
            and q.get("answer") is not None
            and str(q["answer"]).strip().lower() not in {"", "undefined"}
        }
        if len(records) != 150 or {r["id"] for r in records} != frozen:
            raise ValueError("LoCoMo product roster drift")
        _check_calls(calls, len(records))
        protocol = f"archived-product-locomo-semantic/{header['dataset_sha256']}/{MODEL}"
        rows[system] = [
            _binary("locomo", r["id"], header["id"], r["category"], system, protocol, r)
            for r in records
        ]
    files.append(root / "data" / "locomo10.json")
    return _panel(rows, _evidence(root, files))


def _lme(root, plan_path):
    plan = _read(plan_path)
    if plan["model"] != MODEL:
        raise ValueError("LongMemEval product deployment drift")
    comparison = root / "native-comparison"
    files = [comparison / "compare.py", comparison / "requery.py", comparison / "summarize.py"]
    rows = defaultdict(list)
    for job in plan["cohort"]:
        qid, dataset = job["id"], job["dataset"]
        inputs = root / "episodic-qa" / dataset / "inputs.jsonl"
        input_manifest = inputs.with_name("manifest.json")
        archive = _read(input_manifest)
        if archive["sha256"] != job["sha256"] or archive["inputs_sha256"] != _sha(inputs):
            raise ValueError("LongMemEval product cohort task lookup drift")
        (category,) = [r["category"] for r in _lines(inputs) if r["id"] == qid]
        files.extend((inputs, input_manifest))
        protocol = (
            f"archived-product-longmemeval/{dataset}/{job['sha256']}/"
            f"{plan['scorer_sha256']}/{MODEL}"
        )
        native = root / "live-policy-routed" / qid / "gluomem"
        recovered = root / "recovery" / qid
        cognee = comparison / "cognee" / qid
        leaves = {
            "gluomem": recovered if (recovered / "result.json").is_file() else native,
            "mem0": comparison / "mem0" / qid / "first",
            "cognee": cognee
            / (
                "readback"
                if (cognee / "readback/result.json").is_file()
                else "measured"
                if qid == "c960da58"
                else "capacity"
            ),
        }
        for system, leaf in leaves.items():
            result, calls = leaf / "result.json", leaf / "calls.jsonl"
            files.extend((result, calls))
            measured = _read(result)
            if measured["id"] != qid or measured["system"] != system:
                raise ValueError("LongMemEval product receipt binding mismatch")
            _check_calls(calls, 1)
            rows[system].append(_binary(dataset, qid, qid, category, system, protocol, measured))
    receipt = _evidence(root, files)
    receipt["<pilot-plan>"] = _sha(plan_path)
    return _panel(rows, receipt)


def _check_sealed(leaf, names):
    terminal = leaf / "root-status.json"
    if not terminal.is_file():
        return False
    status = _read(terminal)
    if not status.get("complete"):
        return False
    for name in names:
        if status["artifact_sha256"][name] != _sha(leaf / name):
            raise ValueError(f"Changed sealed artifact: {leaf / name}")
    return True


def _compact_beam_plan(leaf):
    return [{k: v for k, v in row.items() if k != "system"} for row in _read(leaf / "plan.json")]


def _beam(root):
    jobs = root / "beam-continuation-runtime-v3/execution-output/jobs"
    names = ("plan.json", "predictions.json", "profile.json")
    matched, product, files = defaultdict(list), [], []
    coverage = Counter()
    for leaf in sorted(jobs.glob("beam-100K-*--gluomem")):
        coverage["visible_product_leaves"] += 1
        if not _check_sealed(leaf, names):
            coverage["incomplete_product_leaves"] += 1
            terminal = leaf / "root-status.json"
            if terminal.is_file():
                files.append(terminal)
            continue
        control = leaf.with_name(leaf.name.removesuffix("gluomem") + "bm25")
        rows = load_outcomes(leaf, benchmark="beam")
        product.extend(rows)
        files.extend(leaf / name for name in (*names, "root-status.json"))
        if (
            not _check_sealed(control, names)
            or _sha(control / "profile.json") != _sha(leaf / "profile.json")
            or _compact_beam_plan(control) != _compact_beam_plan(leaf)
        ):
            coverage["product_leaves_without_matched_control"] += 1
            continue
        coverage["matched_product_leaves"] += 1
        matched["gluomem"].extend(rows)
        matched["bm25"].extend(load_outcomes(control, benchmark="beam"))
        files.extend(control / name for name in (*names, "root-status.json"))
    result = _panel(matched, _evidence(root, files))
    result["product_on_all_verified_leaves"] = _summary(product)
    result["leaf_coverage"] = dict(coverage)
    return result


def _mab(root):
    jobs = root / "mab/full-matrix-v1/jobs"
    names = ("cases.json", "predictions.json", "profile.json", "protocol.json")
    product = jobs / "full-0021-gluomem"
    if not _check_sealed(product, names):
        raise ValueError("Missing sealed GluoMem MAB conflict leaf")
    rows = {"gluomem": load_outcomes(product, benchmark="mab")}
    files = [product / name for name in (*names, "root-status.json")]
    base_protocol = _read(product / "protocol.json")
    base_protocol.pop("system")
    excluded = []
    for suffix, system in (
        (22, "mem0"),
        (23, "no_memory"),
        (24, "bm25"),
        (25, "dense"),
        (26, "hybrid"),
    ):
        ctl = jobs / f"full-{suffix:04d}-{system}"
        if not _check_sealed(ctl, names):
            excluded.append(system)
            continue
        ctl_protocol = _read(ctl / "protocol.json")
        ctl_protocol.pop("system")
        if ctl_protocol != base_protocol or any(
            _sha(ctl / name) != _sha(product / name) for name in ("cases.json", "profile.json")
        ):
            excluded.append(system)
            continue
        rows[system] = load_outcomes(ctl, benchmark="mab")
        files.extend(ctl / name for name in (*names, "root-status.json"))
    result = _panel(rows, _evidence(root, files))
    result["excluded_controls"] = excluded
    return result


def _panel(rows, receipts):
    return {
        "arms": {name: _summary(result) for name, result in rows.items()},
        "control_minus_gluomem_by_native_task": {
            name: _contrast(rows["gluomem"], control)
            for name, control in rows.items()
            if name != "gluomem"
        },
        "input_sha256": receipts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deepseek-archive", type=Path, required=True)
    parser.add_argument("--pilot-plan", type=Path, required=True)
    parser.add_argument("--comprehensive-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "schema": 1,
        "code_sha256": {
            name: _sha(Path(__file__).with_name(name))
            for name in (
                "multitask_product_replay.py",
                "multitask_outcomes.py",
                "multitask_contrast.py",
                "multitask_objective.py",
            )
        },
        "scope": "Archived native product observations; no new inference or common leaderboard",
        "locomo": _locomo(args.deepseek_archive),
        "longmemeval": _lme(args.deepseek_archive, args.pilot_plan),
        "beam": _beam(args.comprehensive_archive),
        "memoryagentbench": _mab(args.comprehensive_archive),
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
