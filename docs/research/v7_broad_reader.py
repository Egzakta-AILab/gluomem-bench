"""Meter all fixed witness arms with identical per-task answer prompts and a local reader."""

import argparse
import json
import re
import string
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from v7_broad_gate import ENDPOINT, complete, read


def generate(messages, max_tokens, grammar=None):
    payload = dict(messages=messages, temperature=0, seed=7, max_tokens=max_tokens)
    if grammar:
        payload["grammar"] = grammar
    req = urllib.request.Request(
        ENDPOINT, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        req, timeout=180
    ) as resp:
        body = json.load(resp)
    return (
        body["choices"][0]["message"]["content"],
        body["usage"]["prompt_tokens"],
        body["usage"]["completion_tokens"],
    )


def normalized(s):
    return " ".join(
        re.sub(
            r"\b(a|an|the)\b", " ", s.lower().translate(str.maketrans("", "", string.punctuation))
        ).split()
    )


def free_score(answer, gold):
    a, b = normalized(answer), normalized(gold)
    if a == b:
        return True, 1.0
    if {a, b} & {"yes", "no", "noanswer"}:
        return False, 0.0
    common = sum((Counter(a.split()) & Counter(b.split())).values())
    return False, 2 * common / max(1, len(a.split()) + len(b.split()))


def rouge_l(answer, reference):
    a = answer.lower().split()
    b = reference.lower().split()
    previous = [0] * (len(b) + 1)
    for token in a:
        cur = [0]
        for j, other in enumerate(b):
            cur.append(previous[j] + 1 if token == other else max(previous[j + 1], cur[-1]))
        previous = cur
    return 2 * previous[-1] / max(1, len(a) + len(b))


def evaluate(row):
    arms = {}
    cache = {}
    for arm, packet in row["packets"].items():
        if packet in cache:
            arms[arm] = cache[packet]
            continue
        if "choices" in row:
            opts = "\n".join(f"{i}. {v}" for i, v in enumerate(row["choices"], 1))
            prompt = (
                f"Evidence:\n{packet}\n\nQuestion:\n{row['question']}\n{opts}\n\n"
                "Choose the best answer. Respond with its number."
            )
            scored = complete(prompt, "1234")
            result = dict(
                correct=scored["choice"] == row["gold_answer"],
                input=scored["input"],
                output=scored["output"],
                choice=scored["choice"],
            )
        elif "field_request" in row:
            from gluomem_bench.optimization.chrono_actions import grade
            from gluomem_bench.optimization.scale_fields import messages, validate

            evidence = []
            remaining = packet
            for src in row["field_sources"]:
                if not remaining:
                    break
                size = min(len(src["excerpt"]), len(remaining))
                assert remaining[:size] == src["excerpt"][:size]
                evidence.append(dict(src, excerpt=remaining[:size]))
                remaining = remaining[size:].removeprefix("\n")
            request = row["field_request"]
            answer, inp, out = generate(messages(request, evidence), 128)
            validated = validate(answer, request, evidence)
            values = (
                None
                if validated is None
                else {k: v[0] if v else None for k, v in validated.items()}
            )
            score = grade(json.dumps(values), row["action_gold"])
            result = dict(
                correct=score["success"],
                unsafe=score["stale_or_withdrawn_output"],
                input=inp,
                output=out,
            )
        elif "action_gold" in row:
            from gluomem_bench.optimization.chrono_actions import grade, messages

            answer, inp, out = generate(messages(row["question"], packet), 96)
            score = grade(answer, row["action_gold"])
            result = dict(
                correct=score["success"],
                unsafe=score["stale_or_withdrawn_output"],
                input=inp,
                output=out,
            )
        else:
            meeting = row["family"].startswith("qmsum")
            system = (
                "Answer the meeting question in a short paragraph using only the evidence."
                if meeting
                else "Answer using the evidence. Return only the short answer without explanation."
            )
            answer, inp, out = generate(
                [
                    dict(role="system", content=system),
                    dict(role="user", content=f"Evidence:\n{packet}\nQuestion: {row['question']}"),
                ],
                96 if meeting else 32,
            )
            em, f1 = free_score(answer, row["free_answer"])
            result = dict(correct=em, f1=f1, input=inp, output=out)
            if meeting:
                result["rouge_l"] = rouge_l(answer, row["free_answer"])
        arms[arm] = cache[packet] = result
    return dict(family=row["family"], id=row["id"], arms=arms)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    a = p.parse_args()
    done = {(r["family"], r["id"]) for r in read(a.output)} if a.output.is_file() else set()
    rows = [
        r
        for path in a.inputs
        for r in read(path)
        if "packets" in r and (r["family"], r["id"]) not in done
    ]
    with a.output.open("a", encoding="utf-8") as out, ThreadPoolExecutor(8) as pool:
        for i, row in enumerate(pool.map(evaluate, rows), 1):
            out.write(json.dumps(row) + "\n")
            if i % 32 == 0:
                out.flush()
    print("Completed", len(rows), "paired reader cases", flush=True)


if __name__ == "__main__":
    main()
