"""Offline MemoryAgentBench validation audit; never dispatches a model request."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from gluomem_bench.bench.mab_suite import CODE_REVISION, DATA_REVISION, MABCase, MABSuite
from gluomem_bench.bench.types import Sample

BENCH_ROOT = Path(__file__).resolve().parents[2]
BANK = "icl_banking77_5900shot_balance"
DETECTIVE = "detective_qa"
_DEMO = re.compile(r"(?m)^([^\r\n]+)\r?\n[ \t]*label:[ \t]*(\d+)[ \t]*$", re.I)
_GOLD_OPTION = re.compile(r"^([A-D])[.)][ \t]*(.+)$", re.S)
_OPTION_LINE = re.compile(r"(?m)^[ \t]*([A-D])[.)][ \t]*(\S[^\r\n]*)")


def digest(text):
    return sha256(text.encode()).hexdigest()


def _normalized(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def _probes(case):
    gold = case.answers[0]
    forms = {
        "reference_verbatim": gold,
        "answer_prefix": f"Answer: {gold}",
        "explanation_after_newline": f"{gold}\nThe evidence supports this choice.",
        "explanation_same_line": f"{gold} because the evidence supports it.",
        "incorrect_control": "unrelated sentinel value",
    }
    if case.source.startswith("icl_"):
        assert gold.isascii() and gold.isdigit()
        return forms | {
            "official_label_prefix": f"label: {gold}",
            "label_prefix_uppercase": f"Label: {gold}",
            "answer_then_label_prefix": f"Answer: label: {gold}",
            "json_label": json.dumps({"label": int(gold)}),
        }
    match = _GOLD_OPTION.match(gold)
    assert match
    letter, text = match.groups()
    return forms | {
        "letter_only": letter,
        "option_text_only": text,
        "json_answer": json.dumps({"answer": gold}),
        "prompt_demo_json_reasoning": json.dumps(
            {"answer": gold, "reasoning": "The evidence supports this choice."}
        ),
        "markdown_fenced_demo_json": "```json\n"
        + json.dumps({"answer": gold, "reasoning": "The evidence supports this choice."})
        + "\n```",
    }


def _worker(root, batch):
    suite = MABSuite([], [])
    suite.root = root
    scorer = suite.scorer()
    results = {}
    for key, entry in batch.items():
        case = entry["case"]
        case["sample"] = Sample(**case["sample"])
        case["answers"] = tuple(case["answers"])
        native = MABCase(**case)
        results[key] = {
            name: scorer.score(native, prediction).value
            for name, prediction in entry["probes"].items()
        }
    return results


def _controls(native, root):
    batch = {key: {"case": asdict(case), "probes": _probes(case)} for key, case in native.items()}
    python = next(
        (
            root / "scorer-venv" / rel
            for rel in ("Scripts/python.exe", "bin/python")
            if (root / "scorer-venv" / rel).is_file()
        ),
        Path(sys.executable),
    )
    result = subprocess.run(
        [
            str(python),
            "-c",
            'import runpy,sys; runpy.run_path(sys.argv.pop(1),run_name="__main__")',
            str(Path(__file__).resolve()),
            "--worker",
            str(root),
        ],
        cwd=BENCH_ROOT,
        input=json.dumps(batch),
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def _packet_metrics(row, native, evidence, full_context):
    if native.source == BANK:
        examples = _DEMO.findall(full_context)
        source_examples = set(examples)
        numbers = [
            label for text, label in _DEMO.findall(evidence) if (text, label) in source_examples
        ]
        history_labels = [label for _, label in examples]
        gold = native.answers[0]
        return {
            "complete_demos_in_packet": len(numbers),
            "distinct_demo_labels_in_packet": len(set(numbers)),
            "gold_label_demo_in_packet": gold in numbers,
            "gold_label_demo_in_source": gold in history_labels,
            "gold_label_demos_in_source": history_labels.count(gold),
            "distinct_demo_labels_in_source": len(set(history_labels)),
            "complete_demos_in_source": len(history_labels),
        }
    gold = _GOLD_OPTION.match(native.answers[0])
    assert gold
    body = _normalized(gold.group(2))
    options = dict(_OPTION_LINE.findall(row.query))
    target_option = options.get(gold.group(1), "")
    body_in_query = body == _normalized(target_option)
    substantive = len(body.split()) > 1 or len(body) >= 4
    return {
        "gold_option_body_matches_final_prompt_option": body_in_query,
        "substantive_gold_body": substantive,
        "exact_gold_body_in_packet": substantive and f" {body} " in f" {_normalized(evidence)} ",
        "exact_gold_body_in_source": substantive
        and f" {body} " in f" {_normalized(full_context)} ",
        "demonstrated_answer_reasoning_json": (
            '{"answer"' in row.query and '"reasoning"' in row.query
        ),
    }


def icl_hash_probe(observed, references, history):
    """Classify exact matches to the published retainable numeric label forms."""
    if not references or not all(label.isascii() and label.isdigit() for label in references):
        raise ValueError("This ICL probe requires bare numeric reference labels")
    labels = {label for _, label in _DEMO.findall(history)} | set(references)
    for label in sorted(labels):
        for name, output in (
            ("bare", label),
            ("label_prefix", f"label: {label}"),
            ("label_prefix_uppercase", f"Label: {label}"),
            ("answer_prefix", f"Answer: {label}"),
        ):
            if observed == digest(output):
                return f"{'gold' if label in references else 'different'}_{name}"
    return "unmatched"


def _hash_match(case, observed, history):
    if case.source.startswith("icl_"):
        return icl_hash_probe(observed, case.answers, history)
    for name, prediction in _probes(case).items():
        if observed == digest(prediction):
            return name
    for letter in "ABCD":
        if observed in {digest(letter), digest(f"{letter}.")}:
            return "bare_option_letter"
    return "unmatched"


def run_icl(source, phase, mab_root, live, out):
    from gluomem_bench.optimization.campaign import write_json

    if not source.startswith("icl_"):
        raise ValueError("Expected an upstream ICL dataset source")
    if phase == "confirmation" and not (live / "outcomes-result.json").is_file():
        raise ValueError("Wait for the main holdout report before running a confirmation probe")
    suite = MABSuite.from_directory(mab_root)
    roster = json.loads((live / "outcomes-manifest.json").read_text(encoding="utf-8"))["rosters"]
    expected = {
        row["example"]
        for row in roster[phase]
        if row["dataset"] == "memoryagentbench" and row["task"] == source
    }
    if not expected:
        raise ValueError(f"No {source} tasks in the frozen {phase} roster")
    template = suite.templates()["get_template"](source, "query", "rag")
    if 'only output "label: {{label}}"' not in template.casefold():
        raise ValueError("The pinned prompt does not request the probed numeric label form")
    cases = {case.sample.id: case for case in suite.cases if case.sample.id in expected}
    if cases.keys() != expected or any(case.source != source for case in cases.values()):
        raise ValueError("Cases differ from the pinned ICL roster")
    history = {item.id: item.context for item in suite.histories}
    scores = _controls(cases, mab_root)
    by_arm = defaultdict(Counter)
    seen = defaultdict(set)
    with (live / "trials.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if f'"arm": "outcome.{phase}.' not in line or f'"task": "{source}"' not in line:
                continue
            row = json.loads(line)
            case = cases[row["example"]]
            arm = row["arm"]
            if case.sample.id in seen[arm]:
                raise ValueError("Duplicate ICL trial")
            seen[arm].add(case.sample.id)
            counter = by_arm[arm]
            counter["native_scored"] += row["status"] == "scored"
            counter["native_exact_match"] += row["value"] == 1
            counter[
                icl_hash_probe(row["answer_sha256"], case.answers, history[case.sample.conv_id])
            ] += 1
    if not by_arm or any(examples != expected for examples in seen.values()):
        raise ValueError("Wait for the complete selected phase before running this ICL diagnostic")
    write_json(
        out,
        {
            "source": source,
            "phase": phase,
            "cases_per_arm": len(expected),
            "code_revision": CODE_REVISION,
            "data_revision": DATA_REVISION,
            "native_control_passes": {
                name: sum(int(result[name]) for result in scores.values())
                for name in next(iter(scores.values()))
            },
            "observed_answer_hash_matches": {key: dict(value) for key, value in by_arm.items()},
        },
    )


def _aggregate(items):
    return {
        key: sum(row[key] for row in items)
        if type(items[0][key]) is bool
        else fmean(row[key] for row in items)
        for key in items[0]
    }


def run(roots, mab_root, live, out):
    from gluomem_bench.optimization.campaign import write_json
    from gluomem_bench.optimization.scaled_panels import build_panels
    from gluomem_bench.optimization.scaled_rank import RankCache

    _, _, validation, _, _ = build_panels(roots, BENCH_ROOT)
    panel = [row for row in validation if row.dataset == "memoryagentbench"]
    assert Counter(row.task for row in panel) == {BANK: 16, DETECTIVE: 16}
    suite = MABSuite.from_directory(mab_root)
    ids = {row.id for row in panel}
    native = {row.sample.id: row for row in suite.cases if row.sample.id in ids}
    passages = {history.id: history.context for history in suite.histories}
    contexts = {key: passages[case.sample.conv_id] for key, case in native.items()}
    control_rows = _controls(native, mab_root)
    frozen = json.loads((live / "outcomes-manifest.json").read_text(encoding="utf-8"))
    validation_reports = json.loads((live / "validation-results.json").read_text(encoding="utf-8"))
    selected = validation_reports["results"] | validation_reports["ablations"]
    if ids != {
        case["example"]
        for case in frozen["rosters"]["validation"]
        if case["dataset"] == "memoryagentbench"
    }:
        raise ValueError("Validation manifest and pinned MAB roster differ")

    receipts = {}
    with (live / "trials.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if (
                '"arm": "outcome.validation.' not in line
                or '"dataset": "memoryagentbench"' not in line
            ):
                continue
            entry = json.loads(line)
            target = (entry["arm"], entry["example"])
            if target in receipts or entry["example"] not in ids:
                raise ValueError("Invalid validation receipt roster")
            receipts[target] = entry

    cache = RankCache(panel)
    rows = {}
    checked = set()
    for name, method in selected.items():
        per_task = defaultdict(list)
        policy = frozen["rank_policies"][method["configuration"]["retrieval"]]
        for case in panel:
            witness = receipts[method["arm"], case.id]
            packet = cache.packet(case, policy)
            if (
                digest(packet.text) != witness["packet_sha256"]
                or packet.bytes_used != witness["bytes"]
            ):
                raise ValueError("Replayed evidence does not match the live packet receipt")
            checked.add((method["arm"], case.id))
            context = contexts[case.id]
            metrics = _packet_metrics(case, native[case.id], packet.text, context)
            per_task[case.task].append(
                (witness, metrics, _hash_match(native[case.id], witness["answer_sha256"], context))
            )
        rows[name] = {
            task: {
                "config": method["configuration"],
                "n": len(items),
                "scored": sum(row["status"] == "scored" for row, _, _ in items),
                "zero": sum(row["value"] == 0 for row, _, _ in items),
                "bytes_mean": fmean(row["bytes"] for row, _, _ in items),
                "judge_calls": sum(row["judge_calls"] for row, _, _ in items),
                "evidence": _aggregate([evidence for _, evidence, _ in items]),
                "answer_hash_format_matches": dict(Counter(match for _, _, match in items)),
            }
            for task, items in per_task.items()
        }
    if checked != receipts.keys():
        raise ValueError("Replayed MAB receipts do not cover the complete validation scope")
    write_json(
        out,
        {
            "code_revision": CODE_REVISION,
            "data_revision": DATA_REVISION,
            "validation_only": True,
            "outbound_model_calls": 0,
            "packet_hash_matches": len(checked),
            "histories_by_task": {
                task: len({case.sample.conv_id for case in native.values() if case.source == task})
                for task in (BANK, DETECTIVE)
            },
            "native_positive_and_format_controls": {
                task: {
                    "cases": sum(case.source == task for case in native.values()),
                    "passing_predictions": dict(
                        Counter(
                            {
                                name: sum(
                                    int(scores[name])
                                    for key, scores in control_rows.items()
                                    if native[key].source == task
                                )
                                for name in next(
                                    scores
                                    for key, scores in control_rows.items()
                                    if native[key].source == task
                                )
                            }
                        )
                    ),
                }
                for task in (BANK, DETECTIVE)
            },
            "live_validation_replay": rows,
        },
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        from contextlib import redirect_stdout

        with redirect_stdout(sys.stderr):
            result = _worker(Path(sys.argv[2]), json.loads(sys.stdin.read()))
        print(json.dumps(result))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--data-dir", action="append", type=Path)
        parser.add_argument("--mab", type=Path, required=True)
        parser.add_argument("--live", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--icl-source", help="Run only numeric-format and hash controls")
        parser.add_argument("--phase", choices=("validation", "confirmation"), default="validation")
        args = parser.parse_args()
        if args.icl_source:
            run_icl(args.icl_source, args.phase, args.mab, args.live, args.out)
        elif args.phase != "validation" or args.data_dir is None:
            parser.error("The complete validation replay requires --data-dir and validation phase")
        else:
            run(args.data_dir, args.mab, args.live, args.out)
