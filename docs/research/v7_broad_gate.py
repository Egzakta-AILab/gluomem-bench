"""Frozen, question-only local routing experiment. Cache one decision per exact question."""

import argparse
import gzip
import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT = (
    "Can this request ordinarily be answered from one record, or does it require comparing, "
    "combining, or tracking information across records? Choose 1 for one record. Choose 2 for "
    "several records or uncertainty. Output only the number."
)
ENDPOINT = "http://127.0.0.1:18643/v1/chat/completions"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        yield from map(json.loads, f)


def complete(prompt, options, system=None):
    messages = ([dict(role="system", content=system)] if system else []) + [
        dict(role="user", content=prompt)
    ]
    payload = dict(
        messages=messages, temperature=0, seed=7, max_tokens=2, grammar=f"root ::= [{options}]"
    )
    req = urllib.request.Request(
        ENDPOINT, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        req, timeout=180
    ) as response:
        body = json.load(response)
    answer = body["choices"][0]["message"]["content"].strip()
    if answer not in options or len(answer) != 1:
        raise ValueError(f"Invalid constrained output {answer!r}")
    return dict(
        choice=answer,
        input=body["usage"]["prompt_tokens"],
        output=body["usage"]["completion_tokens"],
        ms=(time.perf_counter() - start) * 1000,
    )


def run(inputs, output):
    done = {r["qid"] for r in read(output)} if output.is_file() else set()
    queries = {r["question"] for p in inputs for r in read(p)}
    pending = sorted((q for q in queries if digest(q) not in done), key=digest)

    def gate(query):
        try:
            result = complete(query, "12", PROMPT)
        except urllib.error.HTTPError as exc:
            message = exc.read().decode("utf-8", errors="replace").lower()
            if exc.code not in (400, 413) or not any(
                s in message for s in ("context", "too long", "exceed")
            ):
                raise
            # A refused routing request leaves the ordinary broad path available.
            result = dict(choice="2", input=0, output=0, ms=None, fallback="context_rejected")
        return dict(qid=digest(query), **result)

    with output.open("a", encoding="utf-8") as out, ThreadPoolExecutor(8) as pool:
        for i, r in enumerate(pool.map(gate, pending), 1):
            out.write(json.dumps(r) + "\n")
            if i % 128 == 0:
                out.flush()
        print("Completed", len(pending), "unique new questions", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    a = p.parse_args()
    run(a.inputs, a.output)
