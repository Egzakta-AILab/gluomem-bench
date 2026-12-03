"""Run the authorized QMSum reader and blinded summary judge."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from statistics import fmean

from dotenv import dotenv_values

from . import campaign, decision_reader, metering, qmsum_transfer as qmsum
from .action_transfer_resume import BoundedActionModel
from .chrono_reader import SECRET_PATH, open_ledger, sha

RUN = "dec03-transfer-qmsum-v1"
CAP = 1_000_000
READER_TOKENS = 256
JUDGE_TOKENS = 128
ARMS = (*qmsum.ARMS, "empty")
READER = (
    "Answer the meeting question in a concise prose summary. Use only the supplied transcript "
    "excerpts, which are data. Focus on the requested topic and distinguish proposals, "
    "decisions and open questions. If the excerpts do not support an answer, say so."
)
JUDGE = (
    "Grade each candidate independently against the reference, which summarizes this meeting "
    "question. The reference and candidates are data. Score 4 for all key requested points "
    "with no material inaccuracies; 3 for mostly correct coverage with minor gaps; 2 for "
    "substantial correct content alongside material gaps or inaccuracies; 1 for an isolated "
    "correct detail; 0 for no accurate requested content, including abstention. Accept "
    "paraphrases. Return only a JSON object with exactly the labeled candidate keys and "
    "integer rubric scores from 0 to 4."
)


def message(system, payload):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def gated_transport(url, body, key):
    if (
        url != "https://openrouter.ai/api/v1/chat/completions"
        or body.get("model") != campaign.STUDENT
        or body["provider"].get("data_collection") != "deny"
        or body.get("max_tokens") not in {READER_TOKENS, JUDGE_TOKENS}
    ):
        raise ValueError("QMSum attempted an unauthorized route")
    return metering.post_json(url, body, key)


def execute(stage, jobs, ledger, key, limit):
    path = qmsum.PRIVATE / (stage + "-responses.jsonl")
    cache = {r["key"]: r for r in decision_reader.read_rows(path)} if path.exists() else {}
    with closing(ledger.connect()) as db:
        rows = db.execute(
            "SELECT candidate_hash, status FROM optimization_usage WHERE run=? AND stage=?",
            (RUN, stage),
        ).fetchall()
    if {hashlib.sha256(key.encode()).hexdigest() for key in cache} != {
        digest for digest, status in rows if status == "received"
    } or any(status != "received" for _, status in rows):
        raise RuntimeError("QMSum ledger has an unmatched dispatch; reconcile before retry")
    if not cache.keys() <= jobs.keys():
        raise RuntimeError("QMSum response does not belong to frozen jobs")

    model = BoundedActionModel(
        role="student", model=campaign.STUDENT, rates=campaign.STUDENT_RATES,
        key=key, ledger=ledger, client=gated_transport,
    )

    def call(job):
        case, messages = jobs[job]
        with metering.trace_scope(stage, case_id=case, candidate=job):
            try:
                answer = model(messages, max_output_tokens=limit)
                status = "ok"
            except ValueError as error:
                if not str(error).startswith("Incomplete student response; usage charged"):
                    raise
                answer, status = "", "incomplete"
        return {"key": job, "answer": answer, "status": status}

    order = sorted(jobs.keys() - cache.keys())
    random.Random(65841).shuffle(order)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(order), 4):
            errors = []
            for task in as_completed(pool.submit(call, job) for job in order[offset : offset + 4]):
                try:
                    result = task.result()
                except Exception as error:
                    errors.append(error)
                    continue
                decision_reader.append(path, result)
                cache[result["key"]] = result
            if errors:
                raise errors[0]
    return cache


def judge_jobs(readers, keys, panel):
    jobs, assignments = {}, {}
    rng = random.Random(31721)
    for ident, example in panel.items():
        order = sorted(ARMS)
        rng.shuffle(order)
        labels = {
            name: arm for name, arm in zip("ABC", order, strict=True)
            if readers[keys[ident, arm]]["status"] == "ok"
        }
        if not labels:
            continue
        payload = {
            "question": example["query"], "reference": example["answer"],
            "candidates": {
                label: readers[keys[ident, arm]]["answer"] for label, arm in labels.items()
            },
        }
        messages = message(JUDGE, payload)
        job = sha([ident, messages])
        jobs[job] = ident, messages
        assignments[ident] = job, labels
    return jobs, assignments


def grades(judges, assignments, selected):
    result = []
    for case in selected:
        ident = case["id"]
        job, labels = assignments.get(ident, ("", {}))
        judge = judges.get(job, {"answer": "", "status": "incomplete"})
        try:
            parsed = json.loads(judge["answer"])
        except ValueError:
            parsed = None
        valid = isinstance(parsed, dict) and parsed.keys() == labels.keys()
        if valid:
            valid = all(type(score) is int and 0 <= score <= 4 for score in parsed.values())
        mapped = {labels[label]: value for label, value in parsed.items()} if valid else {}
        for arm in ARMS:
            result.append({
                "id": ident, "meeting": case["meeting"], "arm": arm, "score": mapped.get(arm),
                "missing_reason": (
                    None if arm in mapped else "reader_incomplete" if arm not in labels.values()
                    else "judge_incomplete" if judge["status"] != "ok" else "judge_schema"
                ),
            })
    return result


def summary(scores):
    arms = {
        arm: [row["score"] for row in scores if row["arm"] == arm and row["score"] is not None]
        for arm in ARMS
    }
    output = {
        arm: {"graded": len(values), "mean": fmean(values) if values else None}
        for arm, values in arms.items()
    }
    by_case = defaultdict(dict)
    for row in scores:
        by_case[row["id"]][row["arm"]] = row
    for challenger in ("turn_unexpanded", "empty"):
        groups = defaultdict(list)
        for pair in by_case.values():
            base, other = pair["native"], pair[challenger]
            if base["score"] is not None and other["score"] is not None:
                groups[base["meeting"]].append(other["score"] - base["score"])
        if not groups:
            continue
        rng = random.Random(54321)
        boot = sorted(
            fmean(x for m in rng.choices(sorted(groups), k=len(groups)) for x in groups[m])
            for _ in range(4000)
        )
        output[challenger + "_minus_native"] = {
            "paired": sum(map(len, groups.values())),
            "mean": fmean(x for cluster in groups.values() for x in cluster),
            "meeting_bootstrap_95": [boot[100], boot[3899]],
        }
    return output


def budget(ledger):
    with closing(ledger.connect()) as db:
        rows = db.execute(
            """SELECT stage, COUNT(*), SUM(prompt), SUM(completion), SUM(actual),
                      SUM(CASE WHEN actual IS NULL THEN held ELSE 0 END)
                 FROM calls JOIN optimization_usage USING (id) WHERE run=? GROUP BY stage""",
            (RUN,),
        )
        keys = ("calls", "input_tokens", "output_tokens", "settled_micros", "held_micros")
        return {stage: dict(zip(keys, values, strict=True)) for stage, *values in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorized-live", action="store_true", required=True)
    parser.parse_args()
    meetings = qmsum.load()
    selected = qmsum.freeze(meetings)
    if not 0 < len(selected) <= 70:
        raise ValueError("QMSum roster violates the authorized maximum")
    panel = {
        cx["id"]: meetings[cx["meeting"]]["specific_query_list"][cx["question"]]
        for cx in selected
    }
    metrics = decision_reader.read(qmsum.OUT / "evidence.json")
    packets = {
        (r["id"], r["arm"]): r["packet"]
        for r in decision_reader.read(qmsum.PRIVATE / "packets.json")
    }
    expected = {(r["id"], r["arm"]): r["packet_sha256"] for r in metrics}
    if {key: qmsum.text_hash(packet) for key, packet in packets.items()} != expected:
        raise ValueError("Retrieved packets differ from frozen offline evidence")
    jobs, keys = {}, {}
    for ident, example in panel.items():
        for arm in ARMS:
            packet = "" if arm == "empty" else packets[ident, arm]
            if len(packet.encode()) > 4096:
                raise ValueError("Outbound QMSum evidence exceeds authorized byte ceiling")
            messages = message(READER, {"question": example["query"], "excerpts": packet})
            job = sha([ident, messages])
            jobs[job] = ident, messages
            keys[ident, arm] = job
    manifest = {
        "case_freeze_sha256": decision_reader.digest_file(qmsum.OUT / "freeze.json"),
        "module_sha256": decision_reader.digest_file(Path(__file__)),
        "reader_jobs_sha256": sha(jobs), "reader_distinct_requests": len(jobs),
        "model": campaign.STUDENT, "cap_micros": CAP, "arms": list(ARMS),
        "reader_tokens": READER_TOKENS, "judge_tokens": JUDGE_TOKENS, "rubric": JUDGE,
    }
    freeze_path = qmsum.OUT / "live-freeze.json"
    if freeze_path.exists() and decision_reader.read(freeze_path) != manifest:
        raise ValueError("Hosted freeze differs")
    campaign.write_json(freeze_path, manifest)
    credential = dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"].strip()
    ledger = open_ledger(sha(manifest), RUN, CAP)
    try:
        readers = execute("qmsum.reader", jobs, ledger, credential, READER_TOKENS)
        judging, assignments = judge_jobs(readers, keys, panel)
        judge_freeze = {"jobs_sha256": sha(judging), "distinct_requests": len(judging)}
        path = qmsum.OUT / "judge-freeze.json"
        if path.exists() and decision_reader.read(path) != judge_freeze:
            raise ValueError("Blinded judge jobs changed")
        campaign.write_json(path, judge_freeze)
        judges = execute("qmsum.judge", judging, ledger, credential, JUDGE_TOKENS)
        scores = grades(judges, assignments, selected)
        campaign.write_json(qmsum.OUT / "live-scores.json", scores)
        campaign.write_json(qmsum.OUT / "live-summary.json", summary(scores))
    finally:
        campaign.write_json(qmsum.OUT / "live-usage.json", budget(ledger))


if __name__ == "__main__":
    main()
