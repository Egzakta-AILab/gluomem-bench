"""Prepare persona-disjoint and meeting-disjoint lexical/semantic retrieval experiments."""

import argparse
import ast
import csv
import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from . import campaign
from . import qmsum_transfer as qm
from .chrono_reader import sha
from .conversation_transfer import STOP
from .meeting_passages import MeetingIndex
from .multitask_search import _BM25, _terms
from .turn_policy_trial import frozen

OUT = qm.ROOT / "gluomem-bench/autoresearch/scale-261203/transfer"
PRIVATE = qm.ROOT / "tmp/scale-261203-transfer"
PERSONA = qm.ROOT / "tmp/personamem-v2-transfer"
STUDENT = campaign.STUDENT
ENCODER = "all-MiniLM-L6-v2/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SETTINGS = list(itertools.product((0.30, 0.65, 1.0), (0, 0.4), (0, 0.4)))
SCOPES = {"persona": 400, "meetings": 250}


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clip(text, cap):
    """Truncate to a UTF-8 byte budget without emitting a partial character."""
    return text.encode()[:cap].decode("utf8", errors="ignore")


def persona_data():
    if (
        fingerprint(PERSONA / "benchmark.csv")
        != "adf63c4f5bceb51e4faa3ec496e41da04d2eda53eb8d8ccfb3ebf5178e4f26ca"
    ):
        raise ValueError("PersonaMem index differs from pinned release")
    groups = {}
    with (PERSONA / "benchmark.csv").open(encoding="utf-8-sig", newline="") as src:
        for i, r in enumerate(csv.DictReader(src)):
            history = PERSONA / Path(r["chat_history_32k_link"]).name
            if r["sensitive_info"] != "False" or not history.is_file():
                continue
            gid = r["persona_id"]
            if gid not in groups:
                raw = json.loads(history.read_text(encoding="utf8"))["chat_history"]
                turns = [(z["role"], z["content"]) for z in raw]
                groups[gid] = dict(
                    rows=[
                        f"{role}: {value}"
                        if role in {"assistant", "user"} and value.strip()
                        else ""
                        for role, value in turns
                    ],
                    turns=turns,
                    cases=[],
                    file=history.name,
                    history_hash=fingerprint(history),
                )
            g = groups[gid]
            assert history.name == g["file"]
            snippet = [
                (z["role"], z["content"]) for z in json.loads(r["related_conversation_snippet"])
            ]
            turns = g["turns"]
            matches = [j for j in range(len(turns)) if turns[j : j + len(snippet)] == snippet]
            if len(matches) != 1 or not snippet or ("user", r["user_query"]) in turns:
                raise ValueError("Ambiguous snippet or repeated query")
            choices = [r["correct_answer"], *ast.literal_eval(r["incorrect_answers"])]
            if len(set(choices)) != 4:
                raise ValueError("Non-distinct choices")
            random.Random(sha(["scale-options", i])).shuffle(choices)
            g["cases"].append(
                dict(
                    id=f"pm-{i}",
                    group=gid,
                    task=r["conversation_scenario"],
                    query=r["user_query"],
                    choices=choices,
                    gold="ABCD"[choices.index(r["correct_answer"])],
                    support=list(range(matches[0], matches[0] + len(snippet))),
                    oracle=clip("\n".join(f"{role}: {v}" for role, v in snippet), 4096),
                )
            )
    for g in groups.values():
        del g["turns"]
    return groups


def meeting_data():
    meetings = qm.load()
    previous = {(r["meeting"], r["question"]) for r in qm.freeze(meetings)}
    groups = {}
    for i, m in enumerate(meetings):
        lines = qm.transcript(m)
        gid = f"m{i:02}"
        g = groups[gid] = dict(
            rows=[s.rstrip("\n") for s in lines],
            history_hash=qm.text_hash("".join(lines)),
            cases=[],
        )
        for kind in ("specific", "general"):
            for j, r in enumerate(m[kind + "_query_list"]):
                if kind == "specific" and (i, j) in previous:
                    continue
                spans = r.get("relevant_text_span", []) or []
                support = sorted({k for a, b in spans for k in range(int(a), int(b) + 1)})
                g["cases"].append(
                    dict(
                        id=f"qm-{i}-{kind}-{j}",
                        group=gid,
                        task=kind,
                        query=r["query"],
                        gold=r["answer"],
                        support=support,
                    )
                )
    return groups


def chunks(lines, limit):
    """Split turns into bounded excerpts while retaining each turn index."""
    texts, parents = [], []
    for i, line in enumerate(lines):
        line = line.strip()
        while line:
            prefix = clip(line, limit)
            if not prefix:
                raise ValueError("Chunk budget cannot fit the next UTF-8 character")
            if len(prefix) < len(line):
                border = prefix.rfind(" ")
                if border > len(prefix) // 2:
                    prefix = prefix[:border]
            value = prefix.strip()
            if value:
                parents.append(i)
                texts.append(value)
            line = line[len(prefix) :].lstrip()
    return texts, np.array(parents)


def vectors(encoder, strings):
    cache = PRIVATE / "embeddings" / (sha([ENCODER, strings]) + ".npy")
    if not cache.exists():
        if encoder is None:
            raise FileNotFoundError(
                "The frozen embedding cache is incomplete. Run scale_transfer_data with "
                "the source corpus name and the pinned local encoder."
            )
        vec = encoder.encode(
            strings,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        np.save(cache, vec)
    return np.load(cache, allow_pickle=False)


class History:
    def __init__(self, g, encoder, domain):
        self.text, self.parents = chunks(g["rows"], 768)
        self.size = np.array([len(t.encode()) + 1 for t in self.text])
        self.lex = _BM25([Counter(_terms(t)) for t in self.text])
        self.v = vectors(encoder, self.text)
        self.qv = vectors(encoder, [c["query"] for c in g["cases"]])
        self.block = (
            MeetingIndex([t + "\n" for t in g["rows"]], 1536) if domain == "meetings" else None
        )

    def rank(self, c, i):
        words = set(_terms(c["query"]))
        ranked = self.lex.rank(tuple(sorted(words - STOP or words)))
        lex = np.zeros(len(self.text))
        for j, s in ranked:
            lex[j] = s
        if lex.max() > 0:
            lex /= lex.max()
        semantic = self.v @ self.qv[i]
        return lex, np.maximum(0, semantic)

    def packet(self, ranks, program, budget, *, lexical=False):
        lex, sem = ranks
        weight, near, diversity = program
        scores = lex.copy() if lexical else (1 - weight) * lex + weight * sem
        if near:
            spread = scores.copy()
            spread[1:] += near * scores[:-1]
            spread[:-1] += near * scores[1:]
            scores = spread
        picked = []
        room = budget + 1
        while room > 0:
            ok = (self.size <= room) & (scores > 0)
            if not ok.any():
                break
            j = int(np.argmax(np.where(ok, scores, -np.inf)))
            picked.append(j)
            room -= int(self.size[j])
            if diversity:
                sim = self.v @ self.v[j]
                scores = scores * (1 - diversity * np.maximum(0, sim) ** 3)
            scores[j] = -np.inf
        picked.sort()
        return "\n".join(self.text[j] for j in picked), picked


def coverage(g, c, h, picked):
    support = set(c["support"])
    if not support:
        return None
    gold = sum(int(h.size[i]) for i, p in enumerate(h.parents) if p in support)
    got = sum(int(h.size[i]) for i in picked if h.parents[i] in support)
    precision = got / max(1, sum(int(h.size[i]) for i in picked))
    recall = got / max(1, gold)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0


def prepare(domain):
    import torch

    from .chrono_gluo import build_runtime

    torch.set_num_threads(4)
    groups = persona_data() if domain == "persona" else meeting_data()
    folder = OUT / domain
    folder.mkdir(parents=True, exist_ok=True)
    (PRIVATE / "embeddings").mkdir(parents=True, exist_ok=True)
    queries = sum(len(g["cases"]) for g in groups.values())
    assert 0 < queries <= SCOPES[domain]
    order = sorted(groups, key=lambda gid: sha(["transfer-dev-2026-12", domain, gid]))
    dev = set(order[: len(order) // 3])
    frozen(
        folder / "protocol.json",
        dict(
            model=STUDENT,
            encoder=ENCODER,
            settings=SETTINGS_JSON(),
            dev=sorted(dev),
            held=sorted(set(groups) - dev),
            cases=queries,
            byte_limits=[2048, 4096],
            roster={
                k: {"case_ids": [r["id"] for r in g["cases"]], "source_hash": g["history_hash"]}
                for k, g in groups.items()
            },
            select=(
                "Maximize within-group averaged source-text F1 on annotated development only; "
                "earliest setting wins ties."
            ),
        ),
    )
    encoder = build_runtime("none")[1]._load()
    programs = defaultdict(list)
    private = []
    for phase in ("search", "pack"):
        if phase == "pack":
            winner = max(SETTINGS, key=lambda s: fmean(programs[s]))
            scores = {str(k): fmean(v) for k, v in programs.items()}
            frozen(folder / "selection.json", dict(program=list(winner), dev_scores=scores))
        for j, gid in enumerate(order):
            if phase == "search" and gid not in dev:
                continue
            g = groups[gid]
            history = History(g, encoder, domain)
            by_program = defaultdict(list)
            for i, c in enumerate(g["cases"]):
                ranks = history.rank(c, i)
                if phase == "search":
                    if c["support"]:
                        for s in SETTINGS:
                            _, ids = history.packet(ranks, s, 4096)
                            by_program[s].append(coverage(g, c, history, ids))
                else:
                    packets = {}
                    support = {}
                    for arm, setting, limit in (
                        ("lexical", (0, 0, 0), 4096),
                        ("semantic", winner, 4096),
                        ("compact", winner, 2048),
                    ):
                        packets[arm], chosen = history.packet(
                            ranks, setting, limit, lexical=(arm == "lexical")
                        )
                        support[arm] = coverage(g, c, history, chosen)
                    if domain == "meetings":
                        packets["blocks"] = history.block.packet(c["query"], 0)
                    else:
                        packets["oracle"] = c["oracle"]
                        packets["empty"] = ""
                    private.append(
                        {k: v for k, v in c.items() if k not in {"support", "oracle"}}
                        | dict(
                            phase="development" if gid in dev else "held",
                            packets=packets,
                            evidence=support,
                        )
                    )
            for s, vals in by_program.items():
                programs[s].append(fmean(vals))
            if j % 15 == 0:
                print(domain, phase, j, len(order), flush=True)
    frozen(PRIVATE / (domain + ".json"), private)
    frozen(
        folder / "packets.json",
        [
            {k: r[k] for k in ("id", "group", "task", "phase", "evidence")}
            | dict(packets={a: sha(t) for a, t in r["packets"].items()})
            for r in private
        ],
    )
    print(domain, queries, len(groups), winner, flush=True)


def SETTINGS_JSON():
    return [list(s) for s in SETTINGS]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=SCOPES)
    prepare(parser.parse_args().domain)
