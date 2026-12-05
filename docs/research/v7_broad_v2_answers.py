"""Score both V2 text-state haystacks using the upstream domain prompts and answer metrics."""

import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from v7_broad_controls import LOCAL, PRIVATE, RUN, prefix, save
from v7_broad_gate import digest, read
from v7_broad_reader import generate

from gluomem_bench.bench.v2_driver import NativeInterface

TRACE = LOCAL / "trajectory"
LOCAL_STATE = threading.local()


class LocalJudge:
    profile = SimpleNamespace(
        model="local-qwen2.5-1.5b-q4",
        base_url="http://127.0.0.1:18643/v1",
        output_budget=lambda _: 16,
        timeout_seconds=180,
    )

    def generate_messages(self, role, messages, *, top_p):
        assert role == "rubric" and top_p == 1
        grammar = r'root ::= "{\"label\":" [01] "}"'
        text, inp, out = generate(messages, 16, grammar)
        return dict(text=text, prompt_tokens=inp, completion_tokens=out)

    def _latch(self, error):
        raise error


def main():
    questions = {q["id"]: q for q in read(TRACE / "longmemeval-v2-data/questions.jsonl")}
    routes = {
        r["id"]: r["route"]
        for r in read(RUN / "receipts.jsonl.gz")
        if r["family"] == "LongMemEval-V2"
    }
    panel = list(read(PRIVATE / "controls-packets-v2.jsonl.gz"))
    assert len(questions) == 451 and len(panel) == len(routes) == 902
    raw = PRIVATE / "v2-native-answers.jsonl"
    done = {r["case"] for r in read(raw)} if raw.exists() else set()

    def score(row):
        if not hasattr(LOCAL_STATE, "native"):
            LOCAL_STATE.native = NativeInterface(TRACE / "LongMemEval-V2")
        native = LOCAL_STATE.native
        q = questions[row["question_id"]]
        key = digest(row["id"])
        route = routes[key]
        result = dict(case=key, tier=row["tier"], metric=q["eval_function"].split("|")[0])
        for arm in ("wide", "route"):
            if arm == "route" and route == "wide":
                result[arm] = result["wide"]
                continue
            ws = row["witnesses"][:1] if arm == "route" else row["witnesses"]
            packet = prefix("\n".join(w["text"] for w in ws), 2048)
            msgs = native.messages(
                q["domain"], row["question"], None, [dict(type="text", value=packet)]
            )
            answer, inp, out = generate(msgs, 128)
            score = native.score(q, answer, client=LocalJudge())
            result[arm] = dict(
                correct=score["correct"],
                unknown=score["is_unknown"],
                input=inp,
                output=out,
                judge_calls=len(score["judgments"]),
            )
        return result

    with raw.open("a", encoding="utf8") as f, ThreadPoolExecutor(4) as pool:
        for row in pool.map(score, [r for r in panel if digest(r["id"]) not in done]):
            f.write(json.dumps(row) + "\n")
            f.flush()
    rows = list(read(raw))
    assert len(rows) == 902 and {r["case"] for r in rows} == set(routes)
    groups = defaultdict(list)
    for r in rows:
        r["decision"] = routes[r["case"]]
        groups[r["tier"] + "/" + r["metric"]].append(r)
    scores = {
        k: dict(n=len(v), **{a: sum(r[a]["correct"] for r in v) for a in ("wide", "route")})
        for k, v in sorted(groups.items())
    }
    save(
        RUN / "v2-native-answers.json",
        dict(
            mode="text-state packets, original domain prompts, native metrics",
            reader="Qwen2.5-1.5B-Instruct Q4",
            judge="same local model with native prompts and binary JSON grammar",
            scorer_pins=NativeInterface.PINS,
            groups=scores,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
