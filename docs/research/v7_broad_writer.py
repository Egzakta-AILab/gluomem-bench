"""Fixed local writer control on the pinned extraction fixture. No optimization feedback."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from v7_broad_reader import generate

from gluomem_bench.llm.extraction_eval import load_fixture, score_case


def run(c):
    prompt = (
        "Extract the explicitly stated facts or events in the original language. Preserve "
        "the subject, negation, uncertainty, revisions and time. Return only a JSON array "
        'of objects with "text" and optional "event_date" (ISO date). '
        "Use [] when there is no supported item."
    )
    answer, inp, out = generate(
        [
            dict(role="system", content=prompt),
            dict(role="user", content=json.dumps(c.inputs(), default=str, ensure_ascii=False)),
        ],
        320,
    )
    try:
        parsed = json.loads(answer.strip().removeprefix("```json").removesuffix("```").strip())
    except ValueError:
        parsed = None
    result = score_case(c, parsed, purpose="report")
    return dict(
        split=c.split, task=c.task, lang=c.language, score=result.score, input=inp, output=out
    )


if __name__ == "__main__":
    fixture = load_fixture()
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(run, fixture.cases))
    output = Path(__file__).resolve().parents[2] / "autoresearch/loop-261205-broad/writer.json"
    groups = {
        s: {"n": len(cohort), "mean": fmean(r["score"] for r in cohort)}
        for s in sorted({r["split"] for r in rows})
        if (cohort := [r for r in rows if r["split"] == s])
    }
    output.write_text(
        json.dumps(
            dict(
                fixture_sha256=fixture.sha256,
                by_split=groups,
                n=len(rows),
                mean=fmean(r["score"] for r in rows),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
