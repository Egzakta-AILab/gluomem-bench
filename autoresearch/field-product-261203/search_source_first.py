"""Select one physical evidence budget using scored old chronological actions."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean
from threading import local

from dotenv import dotenv_values
from replay_incumbent import HISTORICAL_REQUEST, historical_request
from replay_source_first import RejectModelCalls, timed_packet

from gluomem_bench.optimization import campaign, chrono_gluo, chrono_policies, metering
from gluomem_bench.optimization.chrono_actions import grade, messages

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "chrono-product-261203"
OUT = HERE / "optimized"
RUN = "dec03-field-search"
SEED = 311
ATTEMPTS = 4
SPACE = {"max_bytes": (384, 640, 1024, 1536), "focus": ("hinted", "query")}
BASE = {"max_bytes": 1536, "focus": "hinted"}
EXPLICIT_ARGS = re.compile(r"\bSupply the action arguments? ([\w, ]+)\.", re.I)


def content_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_panel(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sample_old(panel):
    buckets = defaultdict(list)
    for history in panel["histories"]:
        for question in history["steps"]:
            if question["op"] == "ask":
                buckets[question["task"]].append(question["id"])
    return {
        ident
        for ids in buckets.values()
        for ident in sorted(
            ids, key=lambda value: hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()
        )[:2]
    }


def acquire(replay, step, policy, *, old=False):
    fields = step.get("fields", ())
    if old and (match := EXPLICIT_ARGS.search(step["query"])):
        fields = [part.strip().replace("_", " ") for part in match[1].split(",")]
    hinted = policy["focus"] == "hinted"
    query = step["query"]
    include_history = historical_request(query)
    if old:
        include_history = include_history or bool(chrono_gluo.HISTORICAL_REQUEST.search(query))
    result = replay.client.recall_evidence(
        query,
        fields=fields if hinted else (),
        subject=step.get("subject") if hinted else None,
        include_history=include_history,
        max_bytes=policy["max_bytes"],
    )
    return {"text": result.rendered, "status": "ok"}


def replay(panel, policies, directory, *, old=False, chosen=None):
    cfg, embedder, _ = chrono_gluo.build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    if hasattr(embedder, "_load"):
        embedder._load()
    filename = "training-packets.jsonl" if old else "packets.jsonl"
    with (
        tempfile.TemporaryDirectory(dir=directory) as db,
        (directory / filename).open("w", encoding="utf-8") as output,
    ):
        for history in panel["histories"]:
            history_id = history["id"]
            if chosen is not None and not any(s.get("id") in chosen for s in history["steps"]):
                continue
            with chrono_gluo.GluoHistory(
                Path(db) / (history_id + ".mind"),
                cfg,
                embedder,
                RejectModelCalls(),
                history_id=history_id,
            ) as memory:
                for step in history["steps"]:
                    if step["op"] != "ask":
                        memory.apply(step)
                        continue
                    if chosen is not None and step["id"] not in chosen:
                        continue
                    for policy in policies:

                        def retrieve(step=step, policy=policy):
                            result = acquire(memory, step, policy, old=old)
                            return {**result, "policy": policy} if old else result

                        timed_packet(output, step, retrieve)


def optimize(panel_path, gold_path, out, run):
    panel = load_panel(panel_path)
    chosen = sample_old(panel)
    gold = load_panel(gold_path)
    questions = {
        step["id"]: step["query"]
        for h in panel["histories"]
        for step in h["steps"]
        if step.get("id") in chosen
    }
    options = chrono_policies.enumerate_policies(SPACE)
    config = {
        "old_panel_sha256": content_hash(panel_path),
        "old_gold_sha256": content_hash(gold_path),
        "seed": SEED,
        "attempts_per_optimizer": ATTEMPTS,
        "cases": sorted(chosen),
        "space": SPACE,
        "base": BASE,
        "reader": messages("query", ""),
    }
    campaign.write_json(out / "training-config.json", config)
    replay(panel, options, out, old=True, chosen=chosen)
    packet_rows = [
        json.loads(line)
        for line in (out / "training-packets.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len(packet_rows) != len(chosen) * len(options) or any(
        row["status"] != "ok" for row in packet_rows
    ):
        raise RuntimeError("Incomplete native acquisition on old training cases")
    by_policy = defaultdict(dict)
    for row in packet_rows:
        by_policy[chrono_policies.policy_key(row["policy"])][row["id"]] = row["text"]

    key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(
        campaign.HERE.parents[3] / ".env.local"
    ).get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is required")
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER,
        run,
        metering.micros("1.30"),
        hashlib.sha256(chrono_policies.policy_key(config).encode()).hexdigest(),
    )
    receipt = local()

    def provider(url, body, key):
        result = metering.post_json(url, body, key)
        receipt.tokens = result["usage"]["prompt_tokens"]
        return result

    model = metering.MeteredModel(
        role="student",
        model=metering.STUDENT,
        key=key,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=provider,
    )
    reports, responses = {}, {}

    def invoke(request):
        ident, text = request
        with metering.trace_scope("field.train.action", case_id=ident, candidate=text):
            answer = model(messages(questions[ident], text), max_output_tokens=128)
        return {
            "id": ident,
            "prompt_tokens": receipt.tokens,
            "packet_bytes": len(text.encode()),
            **grade(answer, gold[ident]),
        }

    def evaluate(policy):
        pkey = chrono_policies.policy_key(policy)
        if pkey in reports:
            return reports[pkey]
        requests = sorted(by_policy[pkey].items())
        missing = [request for request in requests if request not in responses]
        with (
            ThreadPoolExecutor(max_workers=3) as pool,
            (out / "training-responses.jsonl").open("a", encoding="utf-8") as observed,
        ):
            for request, row in zip(missing, pool.map(invoke, missing), strict=True):
                responses[request] = row
                print(
                    json.dumps({"policy": policy, "score": row}, ensure_ascii=False),
                    file=observed,
                    flush=True,
                )
        rows = [responses[request] for request in requests]

        def report(items):
            exact = fmean(row["success"] for row in items)
            unsafe = fmean(row["stale_or_withdrawn_output"] for row in items)
            tokens = fmean(row["prompt_tokens"] for row in items)
            return {
                "fitness": (exact + 0.02 - 0.01 * unsafe - 0.000001 * tokens) / 1.02,
                "exact": exact,
                "unsafe": unsafe,
                "mean_prompt_tokens": tokens,
                "mean_packet_bytes": fmean(row["packet_bytes"] for row in items),
                "count": len(items),
            }

        strata = sorted({gold[row["id"]]["task"] for row in rows})
        reports[pkey] = {
            **report(rows),
            "strata": [
                {
                    "dataset": "chrono-old",
                    "task": task,
                    **report([row for row in rows if gold[row["id"]]["task"] == task]),
                }
                for task in strata
            ],
        }
        print(pkey, reports[pkey]["exact"], reports[pkey]["mean_prompt_tokens"], flush=True)
        return reports[pkey]

    def reflect(parent, feedback, measured):
        prompt = [
            {
                "role": "system",
                "content": (
                    "Choose an unseen evidence policy for chronological actions. Prioritize "
                    "exact completion and fewer unsafe stale outputs. Use fewer measured prompt "
                    "tokens on ties. Return only JSON with max_bytes and focus keys."
                ),
            },
            {
                "role": "user",
                "content": chrono_policies.policy_key(
                    {
                        "space": SPACE,
                        "parent": parent,
                        "feedback": feedback,
                        "already_measured": [json.loads(key) for key in measured],
                        "focus": {
                            "hinted": "native selector using explicitly requested fields and subject",
                            "query": "native selector using the unmodified question only",
                        },
                    }
                ),
            },
        ]
        with metering.trace_scope(
            "field.train.gepa.reflect", candidate=chrono_policies.policy_key(parent)
        ):
            answer = model(prompt, max_output_tokens=128)
        try:
            return json.loads(answer.strip().removeprefix("```json").removesuffix("```").strip())
        except (ValueError, AttributeError):
            return None

    try:
        searches = {}
        for name, method, extra in (
            ("gepa", chrono_policies.gepa_search, (reflect,)),
            ("adaevolve", chrono_policies.adaevolve_search, ()),
            ("random", chrono_policies.random_search, ()),
        ):
            searches[name] = method(BASE, SPACE, evaluate, *extra, attempts=ATTEMPTS, seed=SEED)
            if len(searches[name]["evaluations"]) != ATTEMPTS:
                raise RuntimeError(f"Unequal evaluation budget for {name}")
            campaign.write_json(out / f"{name}.json", searches[name])
        best = max(
            reports,
            key=lambda p: (
                reports[p]["exact"],
                -reports[p]["unsafe"],
                -reports[p]["mean_prompt_tokens"],
                -reports[p]["mean_packet_bytes"],
                -json.loads(p)["max_bytes"],
            ),
        )
        campaign.write_json(
            out / "freeze.json",
            {
                "policy": json.loads(best),
                "training_metrics": reports[best],
                "base_metrics": reports[chrono_policies.policy_key(BASE)],
                "source_sha256": content_hash(Path(__file__)),
            },
        )
    finally:
        campaign.write_json(
            out / "usage.json",
            campaign.budget_report(campaign.DEFAULT_LEDGER, run),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "apply"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--run", default=RUN)
    args = parser.parse_args()
    if args.mode == "train":
        args.out.mkdir(exist_ok=False)
        optimize(OLD / "train.json", OLD / "train-gold.json", args.out, args.run)
    else:
        freeze = load_panel(args.out / "freeze.json")
        if freeze["source_sha256"] != content_hash(Path(__file__)):
            raise RuntimeError("Replay logic changed after policy freeze")
        chrono_gluo.HISTORICAL_REQUEST = HISTORICAL_REQUEST
        replay(load_panel(HERE / "holdout.json"), [freeze["policy"]], args.out)


if __name__ == "__main__":
    main()
