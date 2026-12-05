"""Meter source-stratified local MAB answers using the pinned deterministic upstream scorers."""

import argparse
import json
import urllib.error
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from v7_broad_gate import digest, read
from v7_broad_reader import generate

from gluomem_bench.bench.mab_suite import JudgeResponse, MABSuite, primary_metric

LOCAL = Path.home() / "AppData/Local/gluomem-evaluations"
OUT = Path(__file__).resolve().parents[3] / "tmp/v7-broad"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-retry", action="store_true")
    retry = parser.parse_args().judge_retry
    suite = MABSuite.from_directory(LOCAL / "comprehensive-20261017/mab")
    scorer = suite.scorer()
    cases = {c.sample.id: c for c in suite.cases}
    queries = {s.id: s.question for s in suite.reader_samples()}
    sources = defaultdict(list)
    for r in read(OUT / "controls-packets-mab.jsonl.gz"):
        sources[r["task"]].append(r)
    rows = [
        r
        for cohort in sources.values()
        for r in sorted(cohort, key=lambda r: digest("mab-broad/" + r["id"]))[:16]
    ]
    if retry:
        rows = [r for r in rows if primary_metric(r["task"]).startswith("llm_")]
    output = OUT / ("mab-judge-retry.jsonl" if retry else "mab-answers.jsonl")
    done = {r["id"] for r in read(output)} if output.is_file() else set()

    def evaluate(r):
        case = cases[r["id"]]
        arms = {}
        cache = {}
        for arm, k in (("one", 1), ("two", 2), ("wide", 4)):
            text = (
                "\n".join(w["text"] for w in r["witnesses"][:k])
                .encode()[:2048]
                .decode(errors="ignore")
            )
            if text not in cache:
                try:
                    ans, inp, out = generate(
                        [
                            dict(
                                role="system",
                                content=(
                                    "Use the supplied memory to answer the request. "
                                    "Follow the requested output format."
                                ),
                            ),
                            dict(role="user", content=f"Memory:\n{text}\n\n{queries[r['id']]}"),
                        ],
                        96,
                    )
                    judgments = []
                    for req in scorer.judge_requests(case, ans):
                        grammar = None
                        if retry and req.role == "answer":
                            grammar = 'root ::= "yes" | "no"'
                        elif retry:
                            names = (
                                [req.role]
                                if req.role != "precision"
                                else ["precision", "sentence_count"]
                            )
                            fields = []
                            for key in names:
                                fields.extend([json.dumps(json.dumps(key) + ":"), "[0-9]+"])
                            if len(names) == 2:
                                fields.insert(2, '","')
                            grammar = 'root ::= "{" ' + " ".join(fields) + ' "}"'
                        verdict, _, _ = generate(
                            [dict(role="user", content=req.prompt)],
                            min(req.max_tokens, 512),
                            grammar,
                        )
                        judgments.append(
                            JudgeResponse(
                                req.case_id,
                                req.role,
                                req.prediction_sha256,
                                req.prompt_sha256,
                                "local-qwen2.5-1.5b-q4",
                                verdict,
                            )
                        )
                    try:
                        score = scorer.score(case, ans, judgments=judgments)
                    except (ValueError, SyntaxError, KeyError):
                        if not judgments:
                            raise
                        cache[text] = dict(
                            native=None,
                            metric=primary_metric(case.source),
                            error="invalid_local_judgment",
                            input=inp,
                            output=out,
                        )
                        arms[arm] = cache[text]
                        continue
                    cache[text] = dict(
                        native=score.value, metric=score.metric, input=inp, output=out
                    )
                except urllib.error.HTTPError as exc:
                    reason = exc.read().decode(errors="replace").lower()
                    if exc.code != 400 or not any(
                        w in reason for w in ("context", "exceed", "too long")
                    ):
                        raise
                    cache[text] = dict(
                        native=None, metric=primary_metric(case.source), error="context_rejected"
                    )
            arms[arm] = cache[text]
        return dict(family=r["family"], id=r["id"], task=r["task"], arms=arms)

    with output.open("a", encoding="utf8") as f, ThreadPoolExecutor(8) as pool:
        for r in pool.map(evaluate, [r for r in rows if r["id"] not in done]):
            f.write(json.dumps(r) + "\n")
            f.flush()
    print("Selected", len(rows), "over", len(sources), "sources", flush=True)


if __name__ == "__main__":
    main()
