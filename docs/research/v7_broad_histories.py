"""Build answer-blind paired witness packets for available longitudinal memory corpora."""

import argparse
import ast
import csv
import gzip
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from v7_broad_gate import digest, read

from gluomem_bench.optimization import late_interaction_bakeoff as bake

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "tmp/v7-broad"
LOCAL = Path.home() / "AppData/Local/gluomem-evaluations"
VEC = HashingVectorizer(n_features=2**18, alternate_sign=False, dtype=np.float32)


def pack(ranked, support, references=(), forbidden=()):
    texts = []
    complete = set()
    arms = {}
    packets = {}
    for uid, text in ranked:
        room = 2048 - sum(len(s.encode()) + 1 for s in texts)
        if room <= 0:
            break
        prefix = text.encode()[:room].decode(errors="ignore")
        if not prefix:
            continue
        texts.append(prefix)
        if prefix == text:
            complete.add(uid)
        body = "\n".join(texts)
        eligible = [ref for ref in references if isinstance(ref, str) and ref]
        stats = dict(
            bytes=len(body.encode()),
            hit=support <= complete if support else None,
            recall=len(support & complete) / len(support) if support else None,
        )
        if eligible:
            stats["values"] = all(v.casefold() in body.casefold() for v in eligible)
        if forbidden:
            stats["exposed"] = any(v.casefold() in body.casefold() for v in forbidden)
        if len(texts) <= 2:
            label = "one" if len(texts) == 1 else "two"
            arms[label] = stats
            packets[label] = body
        arms["wide"] = stats
        packets["wide"] = body
    for label in ("one", "two", "wide"):
        arms.setdefault(
            label,
            arms.get(
                "wide",
                dict(bytes=0, hit=False if support else None, recall=0.0 if support else None),
            ),
        )
        packets.setdefault(label, packets.get("wide", ""))
    return arms, packets


def rank_lex(texts, queries):
    docs = VEC.transform(texts)
    for q in queries:
        scores = (docs @ VEC.transform([q]).T).toarray().ravel()
        yield np.argsort(-scores, kind="stable")[:32]


def cached(reader_ids=frozenset()):
    with (ROOT / "tmp/stage1-feature-cache/stage1_topk_small_d256.pkl").open("rb") as f:
        cached_features = pickle.load(f)
    with (bake.PERSONA_DIR / "benchmark.csv").open(encoding="utf-8-sig", newline="") as f:
        options = list(csv.DictReader(f))
    for family, loader in (
        ("locomo_8", bake.load_locomo_histories),
        ("qmsum_val", bake.load_qmsum_val),
        ("personamem_55", bake.load_personamem_held),
    ):
        histories, _ = loader()
        for h in cached_features[family]:
            units = histories[h["history"]]
            assert [u.uid for u in units] == h["uids"]
            for qa in h["queries"]:
                order = np.argsort(-qa["sem"], kind="stable")[:32]
                arms, packets = pack(
                    ((units[i].uid, units[i].text) for i in order), set(qa["evidence"])
                )
                row = dict(
                    id=qa["id"],
                    family=family,
                    task=qa["task"],
                    group=h["history"],
                    question=qa["query"],
                    support_count=len(qa["evidence"]),
                    arms=arms,
                )
                if (family, qa["id"]) in reader_ids:
                    row["packets"] = packets
                if family == "personamem_55":
                    item = options[int(qa["id"].split("-")[1])]
                    choices = [item["correct_answer"], *ast.literal_eval(item["incorrect_answers"])]
                    random.Random(digest(qa["id"])).shuffle(choices)
                    row.update(
                        packets=packets,
                        choices=choices,
                        gold_answer=str(1 + choices.index(item["correct_answer"])),
                    )
                yield row


def public(reader_ids=frozenset()):
    from gluomem_bench.optimization.multitask_data import _beam

    archive = LOCAL / "comprehensive-20261017/beam/100K-00000-of-00001.parquet"
    cases = _beam(archive, 20, "joint-memory-v1")
    by_history = defaultdict(list)
    for c in cases:
        by_history[c.units[0].session_id].append(c)
    for rows in by_history.values():
        units = rows[0].units
        for c, ranking in zip(
            rows, rank_lex([u.text for u in units], [r.query for r in rows]), strict=True
        ):
            arms, _ = pack(((units[i].id, units[i].text) for i in ranking), set(c.support_ids))
            yield dict(
                id=c.id,
                family="beam_100k",
                task=c.task,
                group=c.group,
                question=c.query,
                support_count=len(c.support_ids),
                arms=arms,
            )
    for family, filename in (
        ("longmemeval_s", "longmemeval_s_cleaned.json"),
        ("longmemeval_oracle", "longmemeval_oracle.json"),
    ):
        path = LOCAL / "qwen-suite-20261016/data" / filename
        from gluomem_bench.config import BenchmarkConfig

        assert digest_file(path) == BenchmarkConfig().datasets[family].sha256
        for c in json.loads(path.read_bytes()):
            units = []
            support = set()
            for si, turns in enumerate(c["haystack_sessions"]):
                for ti, t in enumerate(turns):
                    uid = (si, ti)
                    units.append((uid, f"{t['role']}: {t['content']}"))
                    if t.get("has_answer") is True:
                        support.add(uid)
            ranking = next(rank_lex([t for _, t in units], [c["question"]]))
            arms, packets = pack((units[i] for i in ranking), support)
            row = dict(
                id=c["question_id"],
                group=c["question_id"],
                question=c["question"],
                family=family,
                task=c["question_type"],
                support_count=len(support),
                arms=arms,
            )
            if (family, c["question_id"]) in reader_ids:
                row.update(packets=packets, free_answer=str(c["answer"]))
            yield row


def digest_file(path):
    import hashlib

    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def actions():
    for name in ("", "stress"):
        base = ROOT / "gluomem-bench/autoresearch/chrono-product-261203" / name
        gold = json.loads((base / "holdout-gold.json").read_bytes())
        qs = {
            s["id"]: s
            for h in json.loads((base / "holdout.json").read_bytes())["histories"]
            for s in h["steps"]
            if "query" in s
        }
        for r in read(base / "gluo/packets-holdout.jsonl"):
            if r["arm"] != "gluo_base" or r["status"] != "ok":
                continue
            g = gold[r["id"]]
            refs = [v for v in g["values"].values() if isinstance(v, str)]
            forbidden = [v for v in g["forbidden"] if isinstance(v, str)]
            arms, packets = pack(
                ((e["uid"], e["text"]) for e in r["evidence"] if e["verified"]),
                set(),
                refs,
                forbidden,
            )
            for a in arms:
                body = packets[a].casefold()
                arms[a]["hit"] = all(v.casefold() in body for v in refs) if refs else None
                arms[a]["exposed"] = any(v.casefold() in body for v in forbidden)
            yield dict(
                family="chrono_" + (name or "actions"),
                id=r["id"],
                group=g["history"],
                task=g["task"],
                question=qs[r["id"]]["query"],
                arms=arms,
                forbidden_count=len(forbidden),
                packets=packets,
                action_gold=g,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["cached", "public", "actions"])
    stage = p.parse_args().stage
    with gzip.open(OUT / f"{stage}.jsonl.gz", "wt", encoding="utf-8") as out:
        count = 0
        for row in {"cached": cached, "public": public, "actions": actions}[stage]():
            out.write(json.dumps(row) + "\n")
            count += 1
        print(stage, count, flush=True)
