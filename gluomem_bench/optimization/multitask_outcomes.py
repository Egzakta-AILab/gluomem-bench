"""Import saved question-level answer outcomes without running a reader or judge."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Status = Literal["scored", "missing", "unjudged", "failed", "not_applicable"]


@dataclass(frozen=True)
class QuestionOutcome:
    benchmark: str
    example_id: str
    user_id: str | None
    history_id: str
    task_type: str
    candidate_id: str
    metric: str
    value: float | None
    status: Status
    protocol: str
    source: str
    native_example_id: str | None = None

    def __post_init__(self) -> None:
        if (self.status == "scored") != (self.value is not None):
            raise ValueError("Only scored outcomes carry a value")
        if self.value is not None and not 0 <= self.value <= 1:
            raise ValueError("Answer metric must be in [0, 1]")


def _json(path: Path):
    return json.loads(path.read_bytes())


def _jsonl(data: bytes):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def _index(rows, key):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise ValueError(f"Duplicate question occurrence: {identity}")
        result[identity] = row
    return result


def _binary_result(row):
    if row is None:
        return "missing", None
    status = row["status"]
    if status == "scored":
        if type(row["score"]) is not int or row["score"] not in (0, 1):
            raise ValueError("Expected a binary judged answer")
        return "scored", float(row["score"])
    if row.get("score") is not None:
        raise ValueError("Unscored answer carries a value")
    return ("unjudged" if isinstance(row.get("answer"), str) else "failed"), None


def _episodic(path, benchmark, candidate):
    manifest = _json(path / "manifest.json")
    inputs = (path / "inputs.jsonl").read_bytes()
    dataset = manifest["dataset"]
    if dataset != benchmark or hashlib.sha256(inputs).hexdigest() != manifest["inputs_sha256"]:
        raise ValueError("Episodic QA manifest does not match dataset and input bytes")
    questions = _jsonl(inputs)
    if len(_index(questions, lambda row: row["id"])) != manifest["n"]:
        raise ValueError("Episodic QA manifest does not match planned count")
    metric = "semantic_judge_accuracy" if dataset == "locomo" else "llm_judge_accuracy"
    rubric = "adapted-locomo-semantic" if dataset == "locomo" else "pinned-longmemeval-rubric"
    protocol = f"episodic-qa/{rubric}/deepseek-v4.1-flash-1017/{manifest['sha256']}"
    for index, question in enumerate(questions):
        qid = question["id"]
        path_to_result = path / "scores" / str(index) / "result.json"
        row = _json(path_to_result) if path_to_result.is_file() else None
        if row is not None and row["id"] != qid:
            raise ValueError(f"Episodic QA result does not match planned question {qid}")
        status, score = _binary_result(row)
        history = qid.partition(":qa:")[0] if dataset == "locomo" else qid
        category = question["category"]
        if dataset != "locomo" and "_abs" in qid and category != "abstention":
            category = f"{category}/abstention"
        yield QuestionOutcome(
            benchmark,
            qid,
            None,
            history,
            category,
            candidate,
            metric,
            score,
            status,
            protocol,
            str(path_to_result),
        )


def _locomo_paired(path, candidate):
    manifest = _json(path / "manifest.json")
    rows_path = path / "rows.jsonl"
    rows = _jsonl(rows_path.read_bytes())
    by_arm = _index(rows, lambda row: (row["arm"], row["id"]))
    questions = {}
    for name in ("locomo-packets.jsonl", "retained-packets.jsonl"):
        plan = path.parent / name
        if plan.is_file():
            data = plan.read_bytes()
            if hashlib.sha256(data).hexdigest() == manifest["packets_sha256"]:
                questions = dict.fromkeys(_index(_jsonl(data), lambda item: item["id"]))
                break
    planned = set(questions)
    for row in rows:
        if row["arm"] not in {"before", "after"} or not row["id"].startswith(
            manifest["conv"] + ":qa:"
        ):
            raise ValueError("Paired LoCoMo row has an unexpected arm or history")
        if planned and row["id"] not in planned:
            raise ValueError("Prediction outside the frozen question plan")
        old_category = questions.get(row["id"])
        if old_category is not None and old_category != row["category"]:
            raise ValueError("Paired LoCoMo row has a conflicting category")
        questions[row["id"]] = row["category"]
    protocol = (
        f"paired-locomo-semantic/{manifest['dataset_sha256']}/{manifest['packets_sha256']}"
        f"/{manifest['model']}/{manifest['judge']}"
    )
    for arm in ("before", "after"):
        for qid, category in questions.items():
            row = by_arm.get((arm, qid))
            status, score = "missing", None
            if row is not None:
                status = "unjudged" if isinstance(row.get("answer"), str) else "failed"
                if row.get("valid") is True:
                    if type(row["correct"]) is not bool:
                        raise ValueError("Expected a binary judged answer")
                    status, score = "scored", float(row["correct"])
            yield QuestionOutcome(
                "locomo",
                qid,
                None,
                manifest["conv"],
                category or "unknown",
                f"{candidate}/{arm}",
                "semantic_judge_accuracy",
                score,
                status,
                protocol,
                str(rows_path),
            )


def _load_frozen_rows(path, plan_name, plan_key, row_key):
    plan = _index(_json(path / plan_name), plan_key)
    predictions = path / "predictions.json"
    rows = _index(_json(predictions), row_key) if predictions.is_file() else {}
    if rows.keys() - plan.keys():
        raise ValueError("Prediction outside the frozen question plan")
    return plan, rows, predictions


def _beam(path, candidate):
    from gluomem_bench.bench.beam_scoring import CODE_REVISION, rescore

    plan, rows, source = _load_frozen_rows(
        path, "plan.json", lambda item: item["case_id"], lambda row: row["sample"]["id"]
    )
    profile = _json(path / "profile.json")
    root_status = path / "root-status.json"
    terminal_status = _json(root_status).get("status") if root_status.is_file() else None
    absent = (
        "not_applicable"
        if terminal_status
        in {
            "not_applicable_context_overflow",
            "input_not_admitted_missing_source_clock",
        }
        else "missing"
    )
    for qid, item in plan.items():
        category = item["category"]
        metric = "tau_norm" if category == "event_ordering" else "llm_judge_score"
        row = rows.get(qid)
        score = None
        status = absent
        if row is not None:
            status = "failed" if row["prediction"].get("failure") else "unjudged"
            bundle = row.get("scoring")
            if bundle is not None and status != "failed":
                if (
                    bundle["case"] != dict(item, llm_response=row["prediction"]["answer"])
                    or bundle["judge_profile"] != profile
                ):
                    raise ValueError("BEAM score bundle does not match question and answer")
                raw_score = rescore(bundle)["report_score"]
                score = None if raw_score is None else float(raw_score)
                status = "scored" if score is not None else "unjudged"
        yield QuestionOutcome(
            "beam",
            qid,
            None,
            item["conversation_id"],
            category,
            candidate or item["system"],
            metric,
            score,
            status,
            f"beam-native/{CODE_REVISION}/{item['storage_split']}/{profile['model']}",
            str(source),
        )


def _mab(path, candidate):
    from gluomem_bench.bench.mab_suite import CODE_REVISION, primary_metric

    protocol = _json(path / "protocol.json")
    profile = _json(path / "profile.json")
    if protocol["evidence_kind"] != "native-tasks-adapted-document-ingestion":
        raise ValueError("MAB outcome import requires measured native task artifacts")
    plan, rows, source = _load_frozen_rows(
        path, "cases.json", lambda item: item["sample"]["id"], lambda row: row["case_id"]
    )
    for qid, item in plan.items():
        task = item["source"]
        metric = primary_metric(task)
        row = rows.get(qid)
        score = None
        status = "missing"
        if row is not None:
            if row["source_id"] != item["source_id"]:
                raise ValueError("MAB result does not match native source question")
            native = row.get("score")
            if native is not None:
                identity = (
                    native["case_id"],
                    native["source"],
                    native["metric"],
                    native["scorer_revision"],
                )
                if identity != (qid, task, metric, CODE_REVISION):
                    raise ValueError("MAB result does not match the pinned native metric")
                if type(native["value"]) not in (int, float):
                    raise ValueError("MAB score must be numeric")
                score, status = float(native["value"]), "scored"
            elif row.get("status") == "not_applicable":
                status = "not_applicable"
            else:
                status = "unjudged" if isinstance(row.get("prediction"), str) else "failed"
        yield QuestionOutcome(
            "mab",
            qid,
            None,
            item["sample"]["conv_id"],
            task,
            candidate or protocol["system"],
            metric,
            score,
            status,
            f"{protocol['protocol']}/{CODE_REVISION}/{profile['model']}",
            str(source),
            native_example_id=item["source_id"],
        )


def load_outcomes(
    path: str | Path, *, benchmark: str, candidate_id: str | None = None
) -> list[QuestionOutcome]:
    """Read one recognized historical artifact directory.

    Candidate labels describe the actual recorded arm. Native datasets here lack
    verified user identities, so consumers must use history groups and explicitly
    report that they cannot establish independent users from these artifacts.
    """
    path = Path(path)
    if benchmark == "locomo" and (path / "rows.jsonl").is_file():
        return list(_locomo_paired(path, candidate_id or path.name))
    if benchmark in {"locomo", "longmemeval_s", "longmemeval_oracle"}:
        return list(_episodic(path, benchmark, candidate_id or "gluomem_episodic"))
    if benchmark == "beam":
        return list(_beam(path, candidate_id))
    if benchmark == "mab":
        return list(_mab(path, candidate_id))
    raise ValueError(f"Unsupported benchmark artifact kind: {benchmark}")


def make_grade_request(
    *,
    benchmark: str,
    question: str,
    reference: str,
    prediction: str,
    task_type: str,
    example_id: str,
    longmemeval_scorer: str | Path | None = None,
) -> str:
    """Return the archived semantic judge or pinned LongMemEval rubric prompt.

    Callers supply and meter the model and preserve its identity in the protocol.
    BEAM and MAB use their existing native scorers with bound judge responses.
    """
    if benchmark == "locomo":
        return (
            "Judge whether the prediction conveys the reference answer. Allow equivalent "
            "wording, extra detail and different date formats. Return yes or no.\n"
            + json.dumps(dict(question=question, reference=reference, prediction=prediction))
        )
    if benchmark in {"longmemeval_s", "longmemeval_oracle"}:
        from gluomem_bench.bench.upstream_scoring import load_longmemeval_prompt

        if longmemeval_scorer is None:
            raise ValueError("LongMemEval requires the pinned upstream scorer source")
        prompt = load_longmemeval_prompt(Path(longmemeval_scorer))
        abstention = "_abs" in example_id
        category = task_type.removesuffix("/abstention")
        if category == "abstention":
            # The pinned abstention branch ignores the underlying question category.
            category = "temporal-reasoning"
        return prompt(category, question, reference, prediction, abstention=abstention)
    raise ValueError(f"No binary judge protocol for {benchmark}")


def parse_binary_grade(response: str) -> float | None:
    """Parse the archived strict yes/no convention and retain invalid output as missing."""
    return {"yes": 1.0, "no": 0.0}.get(response.strip().lower())
