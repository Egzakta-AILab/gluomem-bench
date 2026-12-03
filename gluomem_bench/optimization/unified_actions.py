"""Paired native memory comparisons and chronological source-oracle diagnosis."""

import argparse
import hashlib
import json
import random
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from dotenv import dotenv_values

from . import campaign, metering
from .chrono_reader import SECRET_PATH, open_ledger, read_json, rows, sha
from .chrono_report import usage
from .decision_reader import BASE, FRESH, compare, grade_answer, payload_for, question_index
from .decision_reader import OUT as DECISION

OUT = DECISION.parent / "unified-261203"
RUN = "dec03-unified-actions"
# One entry per question in chronological order. '*' includes all active sources.
# '^' selects a retained predecessor; raw source text always comes from the event log.
SOURCES = {
    "rail-ink": ["*", "base", "base", "temporary", "temporary", "^base", "base"],
    "linen-repair": ["book work", "book work", "book", "book", "book note", "*", "*"],
    "frost-jar": ["start", "start", "start", "start", "drawer", "*", "start drawer"],
    "book-shuttle": ["route", "spare", "route spare", "route", "^route", "route", "*"],
    "kiln-cards": [
        "numbers",
        "numbers",
        "numbers",
        "numbers branch",
        "branch",
        "numbers branch",
        "numbers",
    ],
    "chime-tour": ["walk ramble", "capture", "walk", "ramble", "walk ramble", "ramble", "walk"],
    "spool-post": ["start", "pickup", "pickup", "*", "start", "*", "start"],
    "stencil-cove": ["lane", "lane", "lane", "lane", "lane roads", "temp", "lane temp"],
    "night-ribbon": ["setup", "door", "setup", "*", "setup", "^setup", "door"],
    "heron-beads": ["setup", "setup", "*", "setup", "setup borrow", "setup blunt", "setup blunt"],
    "resonant-mast": ["kit", "room", "kit trial", "kit trial", "*", "kit", "kit"],
    "porcelain-sky": ["main", "main launch", "launch", "main", "voucher", "*", "main"],
}


def annotated():
    corpus = read_json(FRESH / "holdout.json")
    witness = {r["id"]: r["evidence"] for r in rows(FRESH / "source-first/sources.jsonl")}
    out = {}
    for h in corpus["histories"]:
        active, history, known = {}, {}, {}
        i = 0
        for s in h["steps"]:
            op = s["op"]
            if op == "write":
                active[s["source"]] = s["text"]
            elif op == "correct":
                history[s["source"]] = active[s["source"]]
                active[s["source"]] = s["text"]
            elif op == "withdraw":
                active.pop(s["source"])
                history.pop(s["source"], None)
            else:
                assert op == "ask"
                selected = SOURCES[h["id"]][i]
                i += 1
                for r in witness[s["id"]]:
                    if r["verified"]:
                        known[r["raw"]] = r["text"].removeprefix(
                            "Superseded historical evidence | "
                        )
                lines = []
                for ref in list(active) if selected == "*" else selected.split():
                    old = ref.startswith("^")
                    quote = (history if old else active)[ref.lstrip("^")]
                    line = known[quote]
                    lines.append(("Superseded historical evidence | " if old else "") + line + "\n")
                text = "".join(lines)
                if len(text.encode()) > 4096:
                    raise ValueError(f"Oracle overflow at {s['id']}")
                out[s["id"]] = {
                    "id": s["id"],
                    "text": text,
                    "status": "ok",
                    "latency_ms": 0,
                    "sources": selected,
                }
        assert i == len(SOURCES[h["id"]])
    return out


def packets():
    result = {
        a: {r["id"]: r for r in rows(p)}
        for a, p in {
            "gluo": FRESH / "source-first/packets.jsonl",
            "mem0": OUT / "mem0/packets.jsonl",
            "cognee": OUT / "cognee/packets.jsonl",
        }.items()
    }
    result["oracle"] = annotated()
    result["empty"] = {
        k: {"id": k, "text": "", "status": "ok", "latency_ms": 0} for k in result["oracle"]
    }
    return result


def run(neutral=False):
    qs = question_index(read_json(FRESH / "holdout.json"))
    native = packets()
    if any(set(ps) != set(qs) for ps in native.values()):
        raise ValueError("Incomplete action roster")
    policy = BASE if neutral else read_json(DECISION / "freeze.json")["arms"]["ada"]
    jobs, keys = {}, {}
    for a, ps in native.items():
        for ident, p in ps.items():
            step = qs[ident]
            payload = payload_for(
                step, p["text"], BASE if step.get("kind") == "ordinary" else policy
            )
            k = sha([ident, payload])
            keys[a, ident] = k
            if p["status"] == "ok":
                jobs[k] = (ident, payload)
    folder = OUT / ("neutral" if neutral else "actions")
    run_id = RUN + "-neutral" if neutral else RUN
    folder.mkdir(exist_ok=True)
    freeze = {
        "arms": list(native),
        "packet_hashes": {a: sha([p["text"] for p in ps.values()]) for a, ps in native.items()},
        "payloads": sha(sorted(jobs)),
        "questions": len(qs),
        "distinct_inputs": len(jobs),
    }
    freeze_path = folder / "freeze.json"
    if freeze_path.exists() and read_json(freeze_path) != freeze:
        raise ValueError("Action inputs changed")
    campaign.write_json(freeze_path, freeze)
    ledger = open_ledger(sha(freeze), run_id, 1_500_000)
    model = metering.MeteredModel(
        role="student",
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"].strip(),
        client=metering.post_json,
        ledger=ledger,
    )
    cache = {r["key"]: r for r in rows(OUT / "actions/responses.jsonl")} if neutral else {}
    cache.update({r["key"]: r for r in rows(folder / "responses.jsonl")})
    order = [k for k in jobs if k not in cache]
    random.Random(491).shuffle(order)

    def call(k):
        ident, msg = jobs[k]
        with metering.trace_scope("unified.actions", case_id=ident, candidate=k):
            try:
                answer = model(msg, max_output_tokens=128)
            except ValueError as err:
                if "Incomplete student response" not in str(err):
                    raise
                answer = ""
        return {"key": k, "id": ident, "answer": answer}

    with (
        (folder / "responses.jsonl").open("a", encoding="utf8") as log,
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        for i in range(0, len(order), 3):
            for r in pool.map(call, order[i : i + 3]):
                cache[r["key"]] = r
                log.write(json.dumps(r) + "\n")
                log.flush()
    with closing(ledger.connect()) as db:
        db.row_factory = sqlite3.Row
        fees = {
            r["candidate_hash"]: dict(r)
            for r in db.execute(
                "SELECT * FROM calls JOIN optimization_usage USING(id) "
                "WHERE run IN (?,?) ORDER BY id",
                (RUN, run_id),
            )
        }
    labels = read_json(FRESH / "holdout-gold.json")
    scores = []
    for (a, i), k in keys.items():
        p = native[a][i]
        served = p["status"] == "ok"
        fee = fees[hashlib.sha256(k.encode()).hexdigest()] if served else {}
        ans = cache[k]["answer"] if served else ""
        scores.append(
            {
                "arm": a,
                "id": i,
                "task": labels[i]["task"],
                "history": labels[i]["history"],
                "kind": qs[i].get("kind", "action"),
                "lookup_ms": p["latency_ms"],
                "reader_ms": fee.get("elapsed_ms", 0),
                "prompt_tokens": fee.get("prompt", 0),
                "completion_tokens": fee.get("completion", 0),
                "microdollars": fee.get("actual", 0),
                "served": served,
                "answer_key": k,
                **grade_answer(ans, labels[i], legacy=True),
            }
        )
    # The paired comparison helper names its reference arm 'incumbent'.
    table = compare([{**s, "arm": "incumbent" if s["arm"] == "gluo" else s["arm"]} for s in scores])
    table["gluo"] = table.pop("incumbent")
    outcome = {(s["arm"], s["id"]): s["success"] for s in scores}
    transitions = {
        a: dict(
            Counter(f"native_{int(outcome[a, i])}_oracle_{int(outcome['oracle', i])}" for i in qs)
        )
        for a in ("gluo", "mem0", "cognee")
    }
    campaign.write_json(folder / "scores.json", scores)
    campaign.write_json(
        folder / "summary.json",
        {
            "systems": table,
            "evidence_transitions": transitions,
            "actual": usage([r for r in fees.values() if r["run"] == run_id]),
        },
    )
    print("Complete:", len(scores), "arm-question comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neutral", action="store_true")
    run(parser.parse_args().neutral)
