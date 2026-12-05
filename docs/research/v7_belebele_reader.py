"""Grade a fixed article-cluster sample with a local llama.cpp reader in four conditions."""

import argparse
import concurrent.futures
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from v7_belebele import digest, load


def build_jobs(rows, languages, count):
    items = list(languages.values())[0]
    links = sorted({link for link, _ in items}, key=lambda x: digest("v7-reader-1/" + x))[:count]
    # One randomly ordered question per selected article, identical across directions.
    chosen = {
        (
            digest(link),
            min(
                (q for article, q in items if article == link),
                key=lambda q: digest(link + "/" + str(q)),
            ),
        ): link
        for link in links
    }
    jobs = []
    for r in rows:
        key = (r["article"], r["q"])
        if key not in chosen:
            continue
        dataset_key = (chosen[key], r["q"])
        qa = languages[r["query"]][dataset_key]
        choices = "\n".join(f"{i}. {qa[f'mc_answer{i}']}" for i in range(1, 5))
        oracle = languages[r["source"]][dataset_key]["flores_passage"]
        for arm, evidence in (
            ("empty", ""),
            ("frame", r["baseline_packet"]),
            ("v7", r["packet"]),
            ("oracle", oracle),
        ):
            prompt = (
                f"Evidence:\n{evidence}\n\nQuestion:\n{qa['question']}\n{choices}\n\n"
                "Choose the best answer. Respond with its number."
            )
            meta = {k: r[k] for k in ("source", "query", "article", "q")}
            jobs.append((dict(meta, arm=arm), prompt, str(qa["correct_answer_num"])))
    if len(jobs) != 6 * 4 * count:
        raise ValueError("Incomplete retrieval panel")
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "replay", "output", "model"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--server", default="llama-server")
    p.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Reproduce the initial failed reader experiment",
    )
    a = p.parse_args()
    with a.replay.open(encoding="utf-8") as f:
        jobs = build_jobs(map(json.loads, f), load(a.data), a.count)
    run_reader(jobs, a.model, a.output, server=a.server, skip_preflight=a.skip_preflight)


def run_reader(jobs, model, output, *, server="llama-server", skip_preflight=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    args = [
        server,
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        "16384",
        "-np",
        "4",
        "-ngl",
        "99",
    ]
    with output.with_suffix(".server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            args,
            stdout=log,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            for _ in range(120):
                if process.poll() is not None:
                    raise RuntimeError(f"Reader exited during startup, see {log.name}")
                try:
                    with http.open(endpoint + "/health", timeout=2) as resp:
                        if resp.status == 200:
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Reader startup timed out")

            def grade(job):
                meta, prompt, correct = job
                payload = {
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "seed": 7,
                    "max_tokens": 2,
                    "grammar": "root ::= [1-4]",
                }
                request = urllib.request.Request(
                    endpoint + "/v1/chat/completions",
                    json.dumps(payload).encode(),
                    {"Content-Type": "application/json"},
                )
                with http.open(request, timeout=120) as resp:
                    body = json.load(resp)
                choice = body["choices"][0]["message"]["content"].strip()
                return dict(
                    meta,
                    prediction=choice,
                    gold=correct,
                    correct=choice == correct,
                    input_tokens=body["usage"]["prompt_tokens"],
                    output_tokens=body["usage"]["completion_tokens"],
                )

            if not skip_preflight:
                colors = ("red", "green", "blue", "yellow")
                checks = []
                for i, color in enumerate(colors, 1):
                    prompt = (
                        f"Evidence: The seal on the parcel is {color}.\n"
                        "Question: What color is the seal?\n1. red\n2. green\n3. blue\n4. yellow\n"
                        "Choose the best answer. Respond with its number."
                    )
                    checks.append(grade(({}, prompt, str(i)))["correct"])
                if sum(checks) < 3:
                    raise RuntimeError(f"Reader failed balanced evidence preflight: {checks}")
                print(f"Reader preflight {sum(checks)}/4", flush=True)

            with (
                output.open("w", encoding="utf-8") as out,
                concurrent.futures.ThreadPoolExecutor(4) as pool,
            ):
                for i, result in enumerate(pool.map(grade, jobs), start=1):
                    out.write(json.dumps(result) + "\n")
                    if i % 32 == 0:
                        out.flush()
                        print(i, "/", len(jobs), flush=True)
        finally:
            process.terminate()
            process.wait(timeout=30)


if __name__ == "__main__":
    main()
