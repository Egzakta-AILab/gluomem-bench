"""Compare role-aware local retrieval embeddings on held people and meetings."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from . import campaign
from .chrono_reader import read_json, sha
from .scale_transfer_data import OUT as ARCHIVE
from .scale_transfer_data import PRIVATE as PRIOR_INPUTS
from .scale_transfer_data import History, chunks, coverage, meeting_data, persona_data
from .turn_policy_trial import frozen

OUT = ARCHIVE.parents[1] / "compact-261203" / "encoder"
PRIVATE = PRIOR_INPUTS.parent / "compact-261203-encoder"
REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b"
DOMAINS = ("persona", "meetings")
CONFIGS = list(product((0.5, 1.0), (0.4, 0.65, 0.9), (0, 0.4), (0, 0.25)))


def groups(domain):
    if domain == "fresh":
        return fresh_meetings()
    return persona_data() if domain == "persona" else meeting_data()


def fresh_meetings():
    from . import qmsum_transfer as qm

    path = PRIOR_INPUTS.parent / "qmsum-val-83d7768.jsonl"
    expected = "fc7444e241bdbe6997c01720d07f1a58b7357284acb73f909766e5a4700db49f"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Validation source differs from the published pinned release")

    def normalized(s):
        return " ".join(re.findall(r"\w+", s.casefold()))

    prior = qm.load()
    prior_histories = {sha(qm.transcript(m)) for m in prior}
    prior_questions = {
        normalized(q["query"])
        for m in prior
        for kind in ("specific", "general")
        for q in m[kind + "_query_list"]
    }
    held = {}
    queues = {}
    for index, s in enumerate(path.read_text(encoding="utf8").splitlines()):
        m = json.loads(s)
        lines = qm.transcript(m)
        gid = f"validation-{index:02}"
        if sha(lines) in prior_histories:
            raise ValueError("Meeting overlaps the previous partition")
        held[gid] = dict(history_hash=sha(lines), rows=[t.rstrip("\n") for t in lines], cases=[])
        candidates = []
        for i, q in enumerate(m["specific_query_list"]):
            support = sorted(
                {k for a, b in q.get("relevant_text_span", []) for k in range(int(a), int(b) + 1)}
            )
            if support and normalized(q["query"]) not in prior_questions:
                candidates.append(
                    dict(
                        id=f"qm-val-{index}-{i}",
                        query=q["query"],
                        gold=q["answer"],
                        task="specific",
                        group=gid,
                        support=support,
                    )
                )
        queues[gid] = sorted(candidates, key=lambda q: sha(["compact-fresh-v1", q["id"]]))
    seen = set(prior_questions)
    ordered = sorted(held, key=lambda gid: sha(["compact-fresh-v1", gid]))
    for gid in ordered + ordered[:4]:
        case = next(c for c in queues[gid] if normalized(c["query"]) not in seen)
        seen.add(normalized(case["query"]))
        held[gid]["cases"].append(case)
    if len(held) != 35 or len({g["history_hash"] for g in held.values()}) != 35:
        raise ValueError("Expected 35 distinct unseen meeting transcripts")
    frozen(
        OUT / "fresh-roster.json",
        dict(
            source_sha=expected,
            prior_sha=qm.SHA,
            prior_histories=len(prior),
            n=39,
            selection="One hash-selected unique annotated question per fresh "
            "meeting, plus a second "
            "in four hash-selected meetings. Excludes normalized prior question texts.",
            policy_selection=sha(read_json(OUT / "selection.json")),
            roster={
                gid: dict(source_hash=g["history_hash"], ids=[c["id"] for c in g["cases"]])
                for gid, g in held.items()
            },
        ),
    )
    return held


def design():
    frozen(
        OUT / "design.json",
        dict(
            revision=REVISION,
            model="google/embeddinggemma-2",
            compare="all-MiniLM-L6-v2",
            controls="Same corpus, 768-byte chunks, same option order and same DeepSeek readers.",
            roles={"document": "title: none | text: ", "query": "task: search result | query: "},
            pooling=(
                "Attention-masked mean with prompt tokens; normalize L2; BF16 text transformer."
            ),
            configurations=[list(s) for s in CONFIGS],
            search="Maximize equal-domain/equal-group annotated source F1 at 2 "
            "KiB on old development "
            "groups only; stable first-setting tie break. Generic signals only.",
            arms=["mini4", "mini2", "gemma4", "gemma2", "mix2"],
            decision="At held group level improve score at same or fewer "
            "measured reader tokens, or "
            "save at least 20% at <=2pp loss on 0..1 score per domain. Compare also with "
            "same-budget reader. Held groups are reused regression data.",
            subgroup=(
                "Persona choice accuracy, QMSum blinded reference rubric "
                "(0..4). Count missing as zero."
            ),
            grades="QMSum reads all arms under the same blinded shuffled joint "
            "grader, including cached "
            "control reader outputs. Persona uses publisher correct option.",
        ),
    )


def encode_cache(fresh=False):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    design()
    snapshot = (
        Path.home() / ".cache/huggingface/hub/models--google--embeddinggemma-2/snapshots" / REVISION
    )
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Pinned experiment requires a BF16 GPU")
    cfg = AutoConfig.from_pretrained(
        snapshot, local_files_only=True, vision_config=None, audio_config=None
    )
    model = (
        AutoModel.from_pretrained(snapshot, config=cfg, local_files_only=True, dtype=torch.bfloat16)
        .eval()
        .cuda()
    )
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    prompts = read_json(snapshot / "config_sentence_transformers.json")["prompts"]
    pool = read_json(snapshot / "1_Pooling/config.json")
    if pool["pooling_mode"] != "mean" or not pool["include_prompt"]:
        raise ValueError("Pooling contract changed")
    private = PRIVATE / "vectors"
    private.mkdir(parents=True, exist_ok=True)
    measurements = []
    for domain in ("fresh",) if fresh else DOMAINS:
        corpus = groups(domain)
        roster = (
            read_json(OUT / "fresh-roster.json")
            if fresh
            else read_json(ARCHIVE / domain / "protocol.json")
        )["roster"]
        for gid, group in corpus.items():
            texts, _ = chunks(group["rows"], 768)
            queries = [c["query"] for c in group["cases"]]
            if group["history_hash"] != roster[gid]["source_hash"]:
                raise ValueError("Source hash mismatch")
            for role, strings in (("Document", texts), ("SearchQuery", queries)):
                name = sha([REVISION, prompts[role], strings])
                dst = private / (name + ".npy")
                stats = private / (name + ".json")
                if not dst.exists() or not stats.exists():
                    start = perf_counter()
                    vectors = np.empty((len(strings), 768), dtype=np.float32)
                    order = sorted(range(len(strings)), key=lambda i: len(strings[i]))
                    token_count = 0
                    with torch.inference_mode():
                        for pos in range(0, len(order), 48):
                            ids = order[pos : pos + 48]
                            batch = tok(
                                [prompts[role] + strings[i] for i in ids],
                                padding=True,
                                truncation=False,
                                return_tensors="pt",
                            ).to("cuda")
                            mask = batch["attention_mask"]
                            token_count += int(mask.sum().item())
                            states = model(**batch).last_hidden_state.float()
                            embeddings = (states * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(
                                dim=1, keepdim=True
                            )
                            vectors[ids] = torch.nn.functional.normalize(embeddings).cpu().numpy()
                    if not np.isfinite(vectors).all() or not np.allclose(
                        np.linalg.norm(vectors, axis=1), 1, atol=1e-4
                    ):
                        raise ValueError("Invalid local embeddings")
                    np.save(dst, vectors, allow_pickle=False)
                    campaign.write_json(
                        stats, dict(seconds=perf_counter() - start, tokens=token_count)
                    )
                measurements.append(
                    dict(
                        domain=domain,
                        group=gid,
                        role=role,
                        items=len(strings),
                        key=name,
                        **read_json(stats),
                    )
                )
            if len(measurements) % 20 == 0:
                print("encoded", domain, gid, len(measurements), flush=True)
    campaign.write_json(
        OUT / ("fresh-encoding.json" if fresh else "encoding.json"),
        dict(device=torch.cuda.get_device_name(), torch=torch.__version__, groups=measurements),
    )


def policy_packet(history, lex, mini, gemma, config, cap):
    encoder_mix, sem_weight, neighbor, novelty = config
    semantic = encoder_mix * gemma + (1 - encoder_mix) * mini
    return history.packet((lex, semantic), (sem_weight, neighbor, novelty), cap)


def prepare(fresh=False):
    design()
    enc = {
        (r["domain"], r["group"], r["role"]): r["key"]
        for r in read_json(OUT / ("fresh-encoding.json" if fresh else "encoding.json"))["groups"]
    }
    scores = defaultdict(lambda: defaultdict(list))
    by_domain = {d: groups(d) for d in (("fresh",) if fresh else DOMAINS)}
    winner = read_json(OUT / "selection.json")["winner"] if fresh else None
    encoder = None
    if fresh:
        import torch

        from .chrono_gluo import build_runtime

        torch.set_num_threads(4)
        encoder = build_runtime("none")[1]._load()
    held = defaultdict(list)
    for phase in ("held",) if fresh else ("dev", "held"):
        for domain, roster in by_domain.items():
            protocol = (
                read_json(OUT / "fresh-roster.json")
                if fresh
                else read_json(ARCHIVE / domain / "protocol.json")
            )
            for gid in roster if fresh else protocol[phase]:
                group = roster[gid]
                if protocol["roster"][gid]["source_hash"] != group["history_hash"]:
                    raise ValueError("Unmatched source")
                history = History(group, encoder, domain)
                vec, qvec = [
                    np.load(PRIVATE / "vectors" / (enc[domain, gid, r] + ".npy"))
                    for r in ("Document", "SearchQuery")
                ]
                gemma_sims = np.maximum(0, qvec @ vec.T)
                group_scores = defaultdict(list)
                for i, c in enumerate(group["cases"]):
                    lex, mini = history.rank(c, i)
                    if phase == "dev":
                        if c["support"]:
                            for conf in CONFIGS:
                                _, ids = policy_packet(
                                    history, lex, mini, gemma_sims[i], conf, 2048
                                )
                                group_scores[conf].append(coverage(group, c, history, ids))
                        continue
                    packets = {}
                    evidence = {}
                    if winner is None:
                        raise ValueError("Select a development winner before packing")
                    for arm, conf, cap in (
                        ("mini4", (0, 0.65, 0.4, 0), 4096),
                        ("mini2", (0, 0.65, 0.4, 0), 2048),
                        ("gemma4", (1, 0.65, 0.4, 0), 4096),
                        ("gemma2", (1, 0.65, 0.4, 0), 2048),
                        ("mix2", winner, 2048),
                    ):
                        packets[arm], ids = policy_packet(
                            history, lex, mini, gemma_sims[i], conf, cap
                        )
                        evidence[arm] = coverage(group, c, history, ids)
                    held[domain].append(
                        {
                            k: c[k]
                            for k in ("id", "query", "group", "task", "gold", "choices")
                            if k in c
                        }
                        | dict(phase="held", packets=packets, evidence=evidence)
                    )
                for conf, vs in group_scores.items():
                    scores[conf][domain].append(fmean(vs))
        if phase == "dev":
            aggregate = {k: fmean(fmean(v[d]) for d in DOMAINS) for k, v in scores.items()}
            winner = max(CONFIGS, key=aggregate.__getitem__)
            frozen(
                OUT / "selection.json",
                dict(
                    winner=list(winner),
                    results=[
                        dict(
                            program=list(c),
                            domains={d: fmean(scores[c][d]) for d in DOMAINS},
                            score=aggregate[c],
                        )
                        for c in CONFIGS
                    ],
                ),
            )
    for domain, rows in held.items():
        original = (
            {}
            if fresh
            else {
                r["id"]: r
                for r in read_json(PRIOR_INPUTS / (domain + ".json"))
                if r["phase"] == "held"
            }
        )
        if not fresh and set(original) != {r["id"] for r in rows}:
            raise ValueError("Roster drift")
        for r in [] if fresh else rows:
            old = original[r["id"]]
            if (
                r["packets"]["mini4"] != old["packets"]["semantic"]
                or r["packets"]["mini2"] != old["packets"]["compact"]
            ):
                raise ValueError("MiniLM baseline packet differs")
        frozen(PRIVATE / (domain + ".json"), rows)
        frozen(
            OUT / (domain + "-packets.json"),
            {r["id"]: {a: sha(p) for a, p in r["packets"].items()} for r in rows},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encode", "prepare"))
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    (encode_cache if args.stage == "encode" else prepare)(args.fresh)
