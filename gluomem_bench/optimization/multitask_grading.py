"""Run admitted benchmark scorers for newly generated answers via caller-owned transport."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from gluomem_bench.bench import beam_scoring, mab_suite
from gluomem_bench.bench.types import Sample
from gluomem_bench.bench.upstream_scoring import load_longmemeval_prompt

from .multitask_outcomes import make_grade_request, parse_binary_grade

if TYPE_CHECKING:
    from .multitask_data import MemorySample


class Grade(TypedDict):
    value: float | None
    metric: str
    protocol: str
    status: str
    judge_calls: int
    details: dict[str, Any]


_MAB_LABEL_PREFIX = re.compile(r"^\s*label\s*:\s*", re.IGNORECASE)
_MAB_NUMERIC_ICL_SOURCES = frozenset(
    {"icl_banking77", "icl_clinic150", "icl_nlu", "icl_trec_coarse", "icl_trec_fine"}
)


def normalize_mab_prediction(source: str, prediction: str) -> str:
    """Normalize known prompt-vs-scorer format mismatches for Eval v2 scoring.

    Historical native scoring keeps raw predictions unchanged by default.
    """
    text = prediction.strip()
    if source in _MAB_NUMERIC_ICL_SOURCES:
        first_line = text.splitlines()[0] if text else ""
        stripped = _MAB_LABEL_PREFIX.sub("", first_line).strip()
        if stripped:
            return stripped
    if source == "detective_qa" and text.startswith("{") and text.endswith("}"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, Mapping):
            ans = parsed.get("answer")
            if isinstance(ans, str) and ans.strip():
                return ans.strip()
    return prediction


class NativeGrader:
    def __init__(
        self,
        *,
        judge_model,
        lme_prompt=None,
        beam=None,
        mab=None,
        mab_python=None,
        normalize_mab: bool = False,
    ):
        self.judge_model = judge_model
        self.lme_prompt = lme_prompt
        self.beam = beam
        self.mab = mab
        self.mab_cases = {} if mab is None else {c.sample.id: c for c in mab.cases}
        self.mab_scorer = None if mab is None else mab.scorer()
        self.mab_python = mab_python
        self.normalize_mab = bool(normalize_mab)
        self.mab_objective_in_process = all(
            importlib.util.find_spec(name) is not None for name in ("editdistance", "rouge_score")
        )

    def score(self, sample: MemorySample, prediction: str, invoke: Callable[..., str]) -> Grade:
        """Grade one complete answer; invoke receives messages and a completion cap."""
        metric, protocol = self._identity(sample)
        calls = 0

        def judge(messages, limit):
            nonlocal calls
            if calls >= 128:
                raise ValueError("BEAM alignment exceeded the per-answer judge call ceiling")
            calls += 1
            response = invoke(messages, max_output_tokens=limit)
            if not isinstance(response, str):
                raise ValueError("Judge transport did not return text")
            return response

        try:
            value, status, details = self._score(sample, prediction, judge)
        except (ValueError, ImportError, subprocess.TimeoutExpired) as error:
            value, status, details = None, "unjudged", {"reason": str(error)}
        return {
            "value": value,
            "metric": metric,
            "protocol": protocol,
            "status": status,
            "judge_calls": calls,
            "details": details,
        }

    def _identity(self, sample):
        dataset = sample.dataset
        if dataset == "locomo":
            return "semantic_judge_accuracy", f"locomo-semantic-binary-v1/{self.judge_model}"
        if dataset.startswith("longmemeval_"):
            return "llm_judge_accuracy", f"longmemeval-pinned-rubric-strict-v1/{self.judge_model}"
        if dataset == "beam_128k":
            metric = "tau_norm" if sample.task == "event_ordering" else "llm_judge_score"
            return metric, f"beam-native/{beam_scoring.CODE_REVISION}/100K/{self.judge_model}"
        case = self.mab_cases.get(sample.id) if dataset == "memoryagentbench" else None
        if case is not None:
            metric = mab_suite.primary_metric(case.source)
            suffix = f"/{self.judge_model}" if metric.startswith("llm_") else ""
            return metric, f"mab-native/{mab_suite.CODE_REVISION}{suffix}"
        return "unavailable", "unavailable"

    def _score(self, sample, prediction, judge):
        if not isinstance(prediction, str):
            return None, "failed", {"reason": "missing complete reader answer"}
        if sample.dataset == "locomo":
            prompt = make_grade_request(
                benchmark=sample.dataset,
                question=sample.query,
                reference=sample.gold,
                prediction=prediction,
                task_type=sample.task,
                example_id=sample.id,
            )
            return _judge_binary(prompt, judge)
        if sample.dataset.startswith("longmemeval_"):
            if self.lme_prompt is None:
                return None, "unavailable", {"reason": "pinned LongMemEval rubric source missing"}
            category = getattr(sample, "native_task", None) or sample.task
            if category == "abstention":
                return None, "unavailable", {"reason": "missing original LongMemEval question type"}
            prompt = self.lme_prompt(
                category,
                sample.query,
                sample.gold,
                prediction,
                abstention="_abs" in sample.id,
            )
            return _judge_binary(prompt, judge)
        if sample.dataset == "beam_128k":
            if self.beam is None:
                return None, "unavailable", {"reason": "pinned BEAM scorer source missing"}
            if sample.task not in beam_scoring.CATEGORIES:
                raise ValueError("Unknown BEAM rubric category")
            rubric = json.loads(sample.gold)
            if not isinstance(rubric, list) or not rubric:
                raise ValueError("BEAM judgment requires a nonempty native rubric")
            native = self.beam.evaluate(
                sample.task,
                rubric,
                prediction,
                sample.query,
                lambda role, messages: judge(messages, 1536 if role == "rubric" else 32),
            )
            result = beam_scoring._result(native, sample.task)
            value = result["report_score"]
            return value, "unjudged" if value is None else "scored", result
        if sample.dataset == "memoryagentbench":
            return self._score_mab(sample, prediction, judge)
        return None, "unavailable", {"reason": "unknown benchmark"}

    def _score_mab(self, sample, prediction, judge):
        case = self.mab_cases.get(sample.id)
        if case is None:
            return None, "unavailable", {"reason": "native MAB case is absent from pinned archive"}
        if sample.task != case.source or tuple(json.loads(sample.gold)) != case.answers:
            raise ValueError("MAB sample differs from frozen native source and answer aliases")
        if sample.query != case.sample.question and sample.query != self.mab.reader_question(case):
            raise ValueError("MAB sample question differs from the pinned native question")
        scored_prediction = (
            normalize_mab_prediction(case.source, prediction) if self.normalize_mab else prediction
        )
        requests = self.mab_scorer.judge_requests(case, scored_prediction)
        if requests:
            responses = tuple(
                mab_suite.JudgeResponse(
                    request.case_id,
                    request.role,
                    request.prediction_sha256,
                    request.prompt_sha256,
                    self.judge_model,
                    judge(
                        [{"role": "user", "content": request.prompt}], min(512, request.max_tokens)
                    ),
                )
                for request in requests
            )
            result = asdict(self.mab_scorer.score(case, scored_prediction, judgments=responses))
        elif self.mab_objective_in_process:
            result = asdict(self.mab_scorer.score(case, scored_prediction))
        elif self.mab_python is not None:
            result = _score_isolated(self.mab_python, self.mab.root, case, scored_prediction)
        else:
            return None, "unavailable", {"reason": "native MAB objective dependencies unavailable"}
        value = result["value"]
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("MAB native score lies outside the valid range")
        return value, "scored", result


def _judge_binary(prompt, judge):
    response = judge([{"role": "user", "content": prompt}], 256)
    value = parse_binary_grade(response)
    return value, "unjudged" if value is None else "scored", {"verdict": response.strip()}


def _first(paths, predicate):
    return next((path for path in paths if predicate(path)), None)


def build_grader(
    data_roots: Sequence[str | Path] | Mapping[str, str | Path] | str | Path,
    *,
    judge_model: str = "transport-selected-adapted-judge",
) -> NativeGrader:
    """Find scorer sources adjacent to the explicit data roots and verify pinned bytes."""
    if isinstance(data_roots, (str, Path)):
        paths = (data_roots,)
    elif isinstance(data_roots, Mapping):
        paths = data_roots.values()
    else:
        paths = data_roots
    roots = tuple(Path(path).expanduser().resolve() for path in paths)
    roots = tuple(dict.fromkeys(path for root in roots for path in (root, root.parent)))
    lme = _first(
        (
            path
            for root in roots
            for path in (
                root,
                root / "longmemeval-scorer.py",
                root / "official" / "longmemeval-scorer.py",
            )
        ),
        lambda path: path.is_file() and path.name == "longmemeval-scorer.py",
    )
    beam = _first(
        (path for root in roots for path in (root, root / "upstream", root / "beam" / "upstream")),
        lambda path: all((path / name).is_file() for name in beam_scoring.SOURCE_SHA256),
    )
    mab = _first(
        (path for root in roots for path in (root, root / "mab")),
        lambda path: all((path / name).is_file() for name in mab_suite.PINNED_FILES),
    )
    python = (
        None
        if mab is None
        else _first(
            (mab / "scorer-venv" / rel for rel in ("Scripts/python.exe", "bin/python")),
            Path.is_file,
        )
    )
    return NativeGrader(
        judge_model=judge_model,
        lme_prompt=None if lme is None else load_longmemeval_prompt(lme),
        beam=None if beam is None else beam_scoring.NativeBeam.from_directory(beam),
        mab=None if mab is None else mab_suite.MABSuite.from_directory(mab),
        mab_python=python,
    )


def _score_isolated(python, root, case, prediction):
    payload = json.dumps({"root": str(root), "case": asdict(case), "prediction": prediction})
    completed = subprocess.run(
        [str(python), "-B", "-m", "gluomem_bench.optimization.multitask_grading"],
        cwd=Path(__file__).resolve().parents[2],
        input=payload,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=30,
    )
    if completed.returncode:
        raise ValueError("isolated native MAB objective scorer failed")
    return json.loads(completed.stdout)


def _isolated_main():
    import sys
    from contextlib import redirect_stdout

    payload = json.loads(sys.stdin.buffer.read())
    case = payload["case"]
    case["sample"] = Sample(**case["sample"])
    case["answers"] = tuple(case["answers"])
    native_case = mab_suite.MABCase(**case)
    suite = mab_suite.MABSuite([], [])
    suite.root = Path(payload["root"])
    with redirect_stdout(sys.stderr):
        result = suite.scorer().score(native_case, payload["prediction"])
    sys.stdout.buffer.write(json.dumps(asdict(result)).encode("utf-8"))


if __name__ == "__main__":
    _isolated_main()
