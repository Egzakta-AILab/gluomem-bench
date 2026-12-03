"""Run one hash-selected control replay of the frozen standard LoCoMo evidence."""

import hashlib
import json
import os
import runpy
import sys
from collections import Counter
from pathlib import Path

replay = runpy.run_path(str(Path(__file__).with_name("locomo-source-replay.py")))
Budget, ReaderClient, ledger, p, inputs, lines = (
    replay[key] for key in ("Budget", "ReaderClient", "ledger", "p", "inputs", "lines")
)
OUT = replay["SUITE"] / "locomo-standard-control"
ORIGINAL = replay["ORIGINAL"]
LIMIT = replay["LIMIT"]
CAP = 70_000
HOLD = 7_000
COUNT = 32
SALT = "gluomem-standard-evidence-rerun:v1:"


class ControlBudget(Budget):
    def begin(self, task):
        self.check()
        if self.calls >= COUNT * 2:
            raise RuntimeError("standard control call cap reached")
        with ledger() as db:
            db.execute("BEGIN IMMEDIATE")
            total, local = db.execute(
                "SELECT COALESCE(SUM(COALESCE(actual,held)),0), "
                "COALESCE(SUM(CASE WHEN job = ? THEN COALESCE(actual,held) ELSE 0 END),0) "
                "FROM calls",
                (OUT.name,),
            ).fetchone()
            if total + HOLD > LIMIT or local + HOLD > CAP:
                raise RuntimeError("standard control budget exhausted")
            self.row = db.execute(
                "INSERT INTO calls(job,task,held) VALUES (?,?,?)", (OUT.name, task, HOLD)
            ).lastrowid
        self.calls += 1
        self.task = task
        p.append(OUT / "calls.jsonl", dict(call=self.calls, task=task, status="started"))

    def finish(self, model, usage, finish, generation_id=None):
        super().finish(model, usage, finish, generation_id)
        if usage["cost"] > HOLD / 1_000_000:
            raise RuntimeError("provider cost exceeded standard control reservation")


def plan():
    _, adapter, _, samples = inputs()
    evidence_path = ORIGINAL / "reader-evidence.jsonl"
    evidence = lines(evidence_path)
    assert [row["id"] for row in evidence] == [sample.id for sample in samples]
    ordered = sorted(
        (sample.id for sample in samples),
        key=lambda sample_id: hashlib.sha256((SALT + sample_id).encode()).digest(),
    )
    return (
        dict(
            salt=SALT,
            ids=ordered[:COUNT],
            dataset_sha256=adapter.sha,
            evidence_sha256=p.digest(evidence_path),
        ),
        {s.id: s for s in samples},
        {row["id"]: row["evidence"] for row in evidence},
    )


def prepare():
    frozen, _, _ = plan()
    OUT.mkdir(exist_ok=False)
    p.dump(OUT / "plan.json", frozen)
    print(json.dumps(frozen), flush=True)


def generate(client, budget, stage, messages, limit):
    if len(json.dumps(messages).encode()) > 16 * 1024 or limit > 512:
        raise ValueError("request exceeds 16 KiB reservation input bound")
    return p.chat(client, budget, stage, messages, limit).text


def live():
    frozen, samples, evidence = plan()
    assert frozen == json.loads((OUT / "plan.json").read_bytes())
    key = (
        os.environ.get("OPENROUTER_API_KEY")
        or p.dotenv_values(p.WORK.parent / ".env.local")["OPENROUTER_API_KEY"]
    )
    budget = ControlBudget(OUT)
    with (OUT / "live.started").open("x", encoding="utf-8"):
        pass
    with ReaderClient(
        headers={"Authorization": "Bearer " + key}, timeout=180, follow_redirects=False
    ) as client:
        for index, sample_id in enumerate(frozen["ids"], 1):
            sample = samples[sample_id]
            result = dict(id=sample.id)
            try:
                answer = generate(
                    client,
                    budget,
                    "reader",
                    p.reader_messages(sample.reader_question, evidence[sample_id]),
                    512,
                )
                judge = (
                    "Judge whether the prediction conveys the reference answer. Allow equivalent "
                    "wording, extra detail and different date formats. Return yes or no.\n"
                    + json.dumps(
                        dict(question=sample.question, reference=sample.gold, prediction=answer)
                    )
                )
                verdict = generate(client, budget, "judge", [dict(role="user", content=judge)], 256)
                if verdict.lower() not in ("yes", "no"):
                    raise ValueError("invalid judge verdict")
                result.update(status="scored", score=int(verdict.lower() == "yes"), answer=answer)
            except (p.httpx.TransportError, RuntimeError, ValueError) as exc:
                if str(exc) in (
                    "standard control budget exhausted",
                    "provider cost exceeded standard control reservation",
                ):
                    raise
                result.update(status="failed", error=str(exc))
            p.append(OUT / "qa.jsonl", result)
            print(f"Finished {index}/{COUNT}", flush=True)


def summarize():
    prior = {row["id"]: row for row in lines(ORIGINAL / "qa.jsonl")}
    current = lines(OUT / "qa.jsonl")
    pairs = Counter()
    answer_identical = 0
    comparisons = []
    for row in current:
        previous = prior[row["id"]]
        if row["status"] != "scored" or previous["status"] != "scored":
            continue
        pairs[f"{previous['score']}->{row['score']}"] += 1
        unchanged = row["answer"] == previous["answer"]
        answer_identical += unchanged
        comparisons.append(
            {
                "id": row["id"],
                "original": previous["score"],
                "rerun": row["score"],
                "answer_identical": unchanged,
            }
        )
    with ledger() as db:
        counts = db.execute(
            "SELECT task,COUNT(*),SUM(prompt),SUM(completion),SUM(actual), "
            "SUM(CASE WHEN actual IS NULL THEN held ELSE 0 END) FROM calls WHERE job = ? "
            "GROUP BY task",
            (OUT.name,),
        ).fetchall()
    report = dict(
        plan=json.loads((OUT / "plan.json").read_bytes()),
        completed=len(current),
        paired=dict(pairs),
        answer_identical=answer_identical,
        ledger=counts,
        comparisons=comparisons,
        failures=[row for row in current if row["status"] != "scored"],
    )
    p.dump(OUT / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "live": live, "summarize": summarize}[sys.argv[1]]()
