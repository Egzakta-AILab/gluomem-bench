"""Article-disjoint development and confirmation for ranked multilingual evidence."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from v7_belebele import LANGS, digest, load


def row_key(r):
    return tuple(r[k] for k in ("source", "query", "article", "q"))


def encode(args, data):
    from gluomem.search.late_interaction import TopKMultiVectorEncoder

    encoder = TopKMultiVectorEncoder(args.model, dim=256, device="cuda", batch_size=16)
    archives = {}
    for role in ("doc", "query"):
        items = sorted(
            {
                r["flores_passage"].strip() if role == "doc" else r["question"]
                for lang in (LANGS[:2] if role == "doc" else LANGS)
                for r in data[lang].values()
            }
        )
        for i in range(0, len(items), 64):
            texts = items[i : i + 64]
            vs = encoder.encode_documents(texts) if role == "doc" else encoder.encode_queries(texts)
            for text, v in zip(texts, vs, strict=True):
                archives[role + digest(text)] = (
                    np.frombuffer(v.to_bytes(), dtype=np.uint8)
                    if role == "doc"
                    else v.astype(np.float16)
                )
        print(role, len(items), flush=True)
    np.savez(args.tokens, **archives)


def articles(data):
    links = {link for link, _ in data[LANGS[0]]}
    by_id = {digest(link): link for link in links}
    dev = {
        digest(link) for link in sorted(links, key=lambda link: digest("v7-reader-1/" + link))[:128]
    }
    chosen = {
        digest(link): min(
            (q for a, q in data[LANGS[0]] if a == link), key=lambda q: digest(link + "/" + str(q))
        )
        for link in links
    }
    return by_id, dev, chosen


def ranks(args, data):
    from gluomem.search.late_interaction import QuantizedMultiVector, cpu_maxsim_rerank_int8

    with np.load(args.tokens) as archive:
        vectors = {
            k: (
                QuantizedMultiVector.from_bytes(archive[k].tobytes())
                if k.startswith("doc")
                else archive[k].astype(np.float32)
            )
            for k in archive.files
        }
    by_id, _, _ = articles(data)
    docs = {
        lang: {
            digest(link): vectors["doc" + digest(r["flores_passage"].strip())]
            for (link, _), r in data[lang].items()
        }
        for lang in LANGS[:2]
    }
    with (
        args.replay.open(encoding="utf-8") as raw,
        gzip.open(args.ranks, "wt", encoding="utf-8") as out,
    ):
        for line in raw:
            r = json.loads(line)
            ids = r["frame_ranking"]
            question = data[r["query"]][by_id[r["article"]], r["q"]]["question"]
            q = vectors["query" + digest(question)]
            batch = [docs[r["source"]][i] for i in ids]
            mean = q.mean(axis=0)
            dense = [float(mean @ d.mean_f16.astype(np.float32)) for d in batch]
            late = cpu_maxsim_rerank_int8(q, batch)
            scores = {k: r[k] for k in ("source", "query", "article", "q")}
            scores.update(
                ids=ids,
                dense=np.argsort(-np.array(dense), kind="stable").tolist(),
                late=np.argsort(-late, kind="stable").tolist(),
            )
            out.write(json.dumps(scores, separators=(",", ":")) + "\n")


POLICIES = (
    "native",
    "dense",
    "late",
    "native_dense",
    "native_late",
    "dense_late",
    "native_double_late",
)


def ordering(row, policy):
    n = len(row["ids"])
    native = np.arange(n)
    if policy == "native":
        return native
    if policy in ("dense", "late"):
        return row[policy]
    prior = np.argsort(row["dense"]) if policy == "dense_late" else native
    second = np.argsort(row["dense"] if policy == "native_dense" else row["late"])
    weights = 2 if policy == "native_double_late" else 1
    return np.argsort(-(1 / (5 + prior) + weights / (5 + second)), kind="stable")


def develop(args, data):
    _, dev, _ = articles(data)
    metrics = {p: [] for p in POLICIES}
    with gzip.open(args.ranks, "rt", encoding="utf-8") as f:
        for r in map(json.loads, f):
            if r["article"] not in dev:
                continue
            for p in POLICIES:
                order = [r["ids"][i] for i in ordering(r, p)]
                metrics[p].append(order.index(r["article"]) + 1 if r["article"] in order else 10000)
    stats = {}
    for name, raw in metrics.items():
        rank = np.array(raw)
        stats[name] = {
            "n": len(raw),
            "mrr": float(np.where(rank < 10000, 1 / rank, 0).mean()),
            "top1": int((rank <= 1).sum()),
            "top2": int((rank <= 2).sum()),
        }
    name = max(stats, key=lambda p: stats[p]["mrr"])
    args.selection.write_text(json.dumps({"ranking": name, "development": stats}, indent=2) + "\n")
    print(name, stats[name])


def packet(passages, ids, k, budget):
    """Faithful verbatim document prefixes. Reserve zero bytes for absent sources."""
    lines = []
    for eid in ids[:k]:
        if budget < 32:
            break
        passage = passages[eid].encode()[: budget - 1].decode(errors="ignore").rstrip()
        if passage:
            lines.append(passage)
            budget -= len(passage.encode()) + 1
    return "\n".join(lines)


def jobs(args, data):
    by_id, dev, chosen = articles(data)
    selected = json.loads(args.selection.read_text())
    policy = selected["ranking"]
    sources = {
        lang: {digest(link): r["flores_passage"].strip() for (link, _), r in data[lang].items()}
        for lang in LANGS[:2]
    }
    planned = []
    with (
        gzip.open(args.ranks, "rt", encoding="utf-8") as f,
        args.replay.open(encoding="utf-8") as replay,
    ):
        for ranks_line, line in zip(f, replay, strict=True):
            r = json.loads(ranks_line)
            base = json.loads(line)
            assert row_key(r) == row_key(base)
            if (r["article"] in dev) != (args.split == "dev") or chosen[r["article"]] != r["q"]:
                continue
            order = [r["ids"][i] for i in ordering(r, policy)]
            passages = sources[r["source"]]
            if args.split == "dev":
                arms = {
                    "incumbent": base["packet"],
                    "one": packet(passages, order, 1, 2048),
                    "two": packet(passages, order, 2, 2048),
                    "short": packet(passages, order, 2, 768),
                }
            else:
                count, budget = {"one": (1, 2048), "two": (2, 2048), "short": (2, 768)}[
                    selected["packing"]
                ]
                arms = {
                    "incumbent": base["packet"],
                    "candidate": packet(passages, order, count, budget),
                    "pack_only": packet(passages, r["ids"], count, budget),
                }
            qa = data[r["query"]][by_id[r["article"]], r["q"]]
            choices = "\n".join(f"{i}. {qa[f'mc_answer{i}']}" for i in range(1, 5))
            for arm, evidence in arms.items():
                meta = dict(zip(("source", "query", "article", "q"), row_key(r), strict=True))
                prompt = (
                    f"Evidence:\n{evidence}\n\nQuestion:\n{qa['question']}\n{choices}\n\n"
                    "Choose the best answer. Respond with its number."
                )
                planned.append(
                    (
                        dict(meta, arm=arm, bytes=len(evidence.encode())),
                        prompt,
                        str(qa["correct_answer_num"]),
                    )
                )
    return planned


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["encode", "rank", "develop", "reader", "freeze"])
    for k in ("data", "model", "tokens", "ranks", "replay", "selection", "output"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--split", choices=["dev", "eval"])
    a = p.parse_args()
    data = load(a.data)
    if a.stage == "freeze":
        with a.output.open(encoding="utf-8") as f:
            rows = list(map(json.loads, f))
        by_arm = {
            arm: [r for r in rows if r["arm"] == arm]
            for arm in ("incumbent", "one", "two", "short")
        }
        if any(
            len(rows) != 768 or len({row_key(r) for r in rows}) != 768 for rows in by_arm.values()
        ):
            raise ValueError("Incomplete development reader panel")
        scores = {
            k: {
                "correct": sum(r["correct"] for r in v),
                "n": len(v),
                "tokens": sum(r["input_tokens"] for r in v) / len(v),
            }
            for k, v in by_arm.items()
        }
        best = max(scores[k]["correct"] for k in ("one", "two", "short"))
        eligible = [k for k in ("one", "two", "short") if best - scores[k]["correct"] <= 0.01 * 768]
        selected = json.loads(a.selection.read_text())
        selected.update(packing=min(eligible, key=lambda k: scores[k]["tokens"]), dev_reader=scores)
        a.selection.write_text(json.dumps(selected, indent=2) + "\n")
        print(selected["packing"], scores)
    elif a.stage == "reader":
        from v7_belebele_reader import run_reader

        run_reader(jobs(a, data), a.model, a.output)
    else:
        {"encode": encode, "rank": ranks, "develop": develop}[a.stage](a, data)


if __name__ == "__main__":
    main()
