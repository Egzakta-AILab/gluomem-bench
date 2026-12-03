"""Retrieve memories using question-only probes, then answer from verbatim evidence."""

import argparse
import hashlib
import json
import socket
from collections import defaultdict
from statistics import fmean

import numpy as np
from dotenv import dotenv_values

from . import campaign
from .action_transfer_resume import BoundedActionModel
from .chrono_reader import SECRET_PATH, open_ledger, read_json, sha
from .compact_encoder import ARCHIVE
from .compact_encoder import OUT as ENCODERS
from .compact_encoder import PRIVATE as CACHE
from .compact_encoder_live import audited
from .qmsum_live import message
from .scale_transfer_data import STUDENT, History, coverage, persona_data, vectors
from .scale_transfer_live import acquire, transport
from .turn_policy_trial import frozen

OUT = ENCODERS.parent / "intent"
PRIVATE = CACHE / "intent"
RUN = "dec03-compact-intent-probes"
PROMPT = (
    "Form two short searches of someone's previous conversations to help answer their current "
    "request. The first searches for a previous related activity or decision. The second searches "
    "for a preference, constraint, or style the user may have stated, using words a user would "
    "have used. Target specific dimensions that would change the response. Do not invent names, "
    "dates or actual preferences. No answer or commentary. "
    "Return a JSON array of two search strings."
)
CONFIGS = [(w, n) for w in (0.3, 0.55, 0.8) for n in (0, 0.4)]


def probe():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    data = persona_data()
    rows = [c for g in data.values() for c in g["cases"]]
    prior = read_json(ARCHIVE / "persona/protocol.json")
    if {r["id"] for r in rows} != {c for e in prior["roster"].values() for c in e["case_ids"]}:
        raise ValueError("Only the approved PersonaMem roster can be sent")
    jobs = {}
    ids = {}
    for r in rows:
        msg = message(PROMPT, dict(request=r["query"]))
        sig = sha([r["id"], msg])
        ids[r["id"]] = sig
        jobs[sig] = (r["id"], msg)
    lock = dict(
        model=STUDENT,
        cap=500000,
        unique_requests=len(jobs),
        manifest=sha(sorted(jobs)),
        prompt=PROMPT,
        configs=[list(s) for s in CONFIGS],
        objective="Choose maximum persona-macro annotated source byte F1 at 2 KiB on the original "
        "27 development personas. Test on the original 55 held personas. Include "
        "one probe call in every end-to-end cost, token and serial latency estimate.",
        policy="Average two probe embeddings via maximum passage similarity. Mix the original "
        "query cosine with the expanded cosine, then use 35% original BM25 and 65% "
        "semantic relevance, boost user-authored turns by 30%, pack 2 or 4 KiB.",
    )
    frozen(OUT / "design.json", lock)
    socket.getaddrinfo("openrouter.ai", 443)
    ledger = open_ledger(sha(lock), RUN, lock["cap"])
    model = BoundedActionModel(
        role="student",
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
        model=STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=transport,
    )
    answers = acquire(jobs, "intent", "probes", ledger, model, 128, cache_dir=PRIVATE)
    fees = audited(answers, RUN, "intent.probes", jobs, 128)
    records = {}
    costs = {}
    for row in rows:
        sig = ids[row["id"]]
        try:
            queries = json.loads(answers[sig]["answer"])
        except ValueError:
            queries = None
        usable = (
            isinstance(queries, list)
            and len(queries) == 2
            and all(isinstance(s, str) and 1 <= len(s.strip()) <= 400 for s in queries)
        )
        records[row["id"]] = queries if usable else [row["query"], row["query"]]
        fee = fees[hashlib.sha256(sig.encode()).hexdigest()]
        costs[row["id"]] = dict(
            fallback=not usable,
            tokens=fee["prompt"] + fee["completion"],
            micros=fee["actual"],
            ms=fee["elapsed_ms"],
        )
    frozen(PRIVATE / "probes.json", records)
    campaign.write_json(OUT / "probes.json", costs)


def pack(history, lexical, original, expanded, speaker, conf, cap):
    weight, neighbor = conf
    merged = (0.35 * lexical + 0.65 * ((1 - weight) * original + weight * expanded)) * (
        1 + 0.3 * speaker
    )
    return history.packet((merged, original), (0, neighbor, 0), cap)


def prepare():
    import torch

    from .chrono_gluo import build_runtime

    torch.set_num_threads(4)
    encoder = build_runtime("none")[1]._load()
    data = persona_data()
    split = read_json(ARCHIVE / "persona/protocol.json")
    queries = read_json(PRIVATE / "probes.json")
    scores = defaultdict(list)
    winner = None
    rows = []
    for phase in ("dev", "held"):
        for gid in split[phase]:
            g = data[gid]
            h = History(g, None, "persona")
            probes = vectors(encoder, [s for c in g["cases"] for s in queries[c["id"]]])
            spans = np.maximum(0, (probes @ h.v.T).reshape(len(g["cases"]), 2, len(h.text))).max(
                axis=1
            )
            speaker = np.array([g["rows"][p].startswith("user:") for p in h.parents])
            group_scores = defaultdict(list)
            for i, c in enumerate(g["cases"]):
                lex, sem = h.rank(c, i)

                if phase == "dev":
                    for conf in CONFIGS:
                        _, ids = pack(h, lex, sem, spans[i], speaker, conf, 2048)
                        group_scores[conf].append(coverage(g, c, h, ids))
                else:
                    if winner is None:
                        raise ValueError("Missing precommitted winner")
                    packets, evidence = {}, {}
                    for arm, conf, cap in (
                        ("mini4", (0, 0.3), 4096),
                        ("mini2", (0, 0.3), 2048),
                        ("probe4", winner, 4096),
                        ("probe2", winner, 2048),
                    ):
                        packets[arm], ids = pack(h, lex, sem, spans[i], speaker, conf, cap)
                        evidence[arm] = coverage(g, c, h, ids)
                    rows.append(
                        {k: c[k] for k in ("id", "query", "group", "task", "choices", "gold")}
                        | dict(phase=phase, packets=packets, evidence=evidence)
                    )
            for conf, vs in group_scores.items():
                scores[conf].append(fmean(vs))
        if phase == "dev":
            winner = max(CONFIGS, key=lambda c: fmean(scores[c]))
            frozen(
                OUT / "selection.json",
                dict(winner=list(winner), scores={str(k): fmean(v) for k, v in scores.items()}),
            )
    baseline = read_json(ARCHIVE / "persona-profile/packets.json")
    if {r["id"]: sha(r["packets"]["mini4"]) for r in rows} != baseline:
        raise ValueError("User-weighted control changed")
    frozen(PRIVATE / "persona.json", rows)
    frozen(
        OUT / "persona-packets.json",
        {r["id"]: {a: sha(t) for a, t in r["packets"].items()} for r in rows},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "prepare"))
    (probe if parser.parse_args().stage == "probe" else prepare)()
