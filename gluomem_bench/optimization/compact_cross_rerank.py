"""Fixed local MiniLM reranking over admitted EmbeddingGemma2 LoCoMo turns."""

import argparse
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

from gluomem_bench.bench.suite_campaign import reader_messages

from . import campaign
from . import compact_sdk_comparison as compact
from . import compact_semantic_bridge as gemma
from . import compact_write_card_answers as stats
from . import scale_native_bridge as bridge
from . import scale_native_replay as native
from .chrono_reader import read_json, rows, sha
from .conversation_transfer import STOP
from .multitask_search import _BM25, _terms
from .scaled_campaign_report import _meter_rows

OUT = compact.OUT.parent / "rerank"
MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
WEIGHTS = gemma.OUT.parents[2].parent / "tmp/compact-rerank-minilm-233902d"
RUN = "dec03-compact-gemma-cross-rerank-v1"
CAP = 500_000
TOP = 32
MIX = 0.65
PAIR_CAP = 256
WORDPIECES = 512
ARMS = {
    "cross_2048": (2048, None, "gemma_hybrid_2048", True),
    "cross_4096": (4096, None, "gemma_hybrid_4096", True),
    "cross_512wp": (4096, WORDPIECES, "gemma_hybrid_2048", True),
    "gemma_512wp": (4096, WORDPIECES, "gemma_hybrid_2048", False),
}


def design():
    git_files = (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
    )
    value = {
        "model": MODEL,
        "revision": REVISION,
        "file_sha256": {f: bridge.file_sha(WEIGHTS / f) for f in git_files},
        "previous_gemma_design_sha": sha(read_json(gemma.OUT / "design.json")),
        "previous_gemma_dispatch_sha": sha(read_json(gemma.OUT / "dispatch.json")),
        "arms": {arm: list(cfg) for arm, cfg in ARMS.items()},
        "top_candidates_per_rank": TOP,
        "cross_rank_weight": MIX,
        "pair_max_wordpieces": PAIR_CAP,
        "mix": "RRF with offset 10; same-session Gemma remains 35% of candidate ordering.",
        "wordpiece_budget": "512 WordPieces from local MiniLM tokenizer; report provider tokens.",
        "whole_turns": True,
        "speaker_and_observed_date": True,
        "hosting": "in-process local only",
        "caption": "Model comparison on two previously measured fixed histories.",
        "reader_and_judge": "Original 512/256 pinned DeepSeek common rubric, collection denied.",
        "new_provider_cap_microusd": CAP,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    compact.frozen(OUT / "design.json", value)
    return value


def original():
    prior, jobs, traces, controls = gemma.settled()
    report = read_json(gemma.OUT / "results.json")
    if report["dispatch_sha"] != sha(prior):
        raise ValueError("Existing Gemma baseline differs from published result")
    roster, reused, _, _ = gemma.controls_and_roster()
    existing = {r["request"]: r for r in rows(gemma.OUT / "grades.jsonl")}
    paid = defaultdict(list)
    for r in _meter_rows(campaign.DEFAULT_LEDGER, (gemma.RUN,)):
        if r["actual"] is not None:
            paid[r["candidate_hash"]].append(r)
    for request, (sample, payload) in jobs.items():
        grade = existing[request]
        fee = paid[compact.receipt_key(request)]
        if grade["score"] is not None:
            if len(fee) != 2:
                raise ValueError("Frozen baseline grade lacks settled reader/judge receipts")
            reused[(str(sample.id), sha(payload))] = request
        traces[request] = grade, fee
    for arm in prior["entries"]:
        controls[arm["group"]].append(arm)
    return roster, reused, traces, controls, prior


def ranks(units, lexical, dense, arm):
    weight = gemma.ARMS[arm][1]
    score = weight * np.maximum(0, dense) + (1 - weight) * lexical
    session = [u.session_id for u in units]
    same = np.array(
        [a is not None and a == b for a, b in zip(session[:-1], session[1:], strict=True)]
    )
    spread = score.copy()
    spread[1:] += gemma.ADJACENT * score[:-1] * same
    spread[:-1] += gemma.ADJACENT * score[1:] * same
    return [int(i) for i in np.argsort(-spread, kind="stable") if spread[i] > 0]


def rerank(base, logits):
    shortlist = base[:TOP]
    ordered = sorted(shortlist, key=lambda i: (-logits[i], i))
    base_pos, cross_pos = ({i: p for p, i in enumerate(rank, 1)} for rank in (shortlist, ordered))
    mixed = sorted(
        shortlist, key=lambda i: (-((1 - MIX) / (10 + base_pos[i]) + MIX / (10 + cross_pos[i])), i)
    )
    return mixed + base[TOP:]


class CrossEncoder:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(
            WEIGHTS,
            local_files_only=True,
            trust_remote_code=False,
        )
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                WEIGHTS,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
            )
            .eval()
            .to(self.device)
        )

    def score(self, query, texts):
        start = perf_counter()
        logits = []
        size = 0
        with self.torch.inference_mode():
            for offset in range(0, len(texts), 32):
                part = texts[offset : offset + 32]
                payload = self.tokenizer(
                    [query] * len(part),
                    part,
                    padding=True,
                    truncation="only_second",
                    max_length=PAIR_CAP,
                    return_tensors="pt",
                ).to(self.device)
                size += int(payload["attention_mask"].sum())
                result = self.model(**payload).logits.float().flatten().cpu().tolist()
                logits.extend(result)
        if len(logits) != len(texts) or not np.isfinite(logits).all():
            raise ValueError("Local cross-encoder returned malformed candidate scores")
        return logits, size, (perf_counter() - start) * 1000

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False, verbose=False))


def pack(units, ranked, lengths, nonce, cap, tokenizer):
    chosen = []
    for index in ranked:
        n = len((units[index].text + "\n").encode())
        length = lengths[index] if nonce is not None else 0
        if n <= cap and (nonce is None or length <= nonce):
            chosen.append(index)
            cap -= n
            if nonce is not None:
                nonce -= length
    sentence = "".join(units[i].text + "\n" for i in sorted(chosen))
    return sentence, sorted(chosen), tokenizer.count(sentence)


def prepare():
    lock = design()
    sources, proof, _ = gemma.reconstruct()
    roster, reused, _, _, prior = original()
    compare = {(r["id"], r["arm"]): r["packet_sha"] for r in prior["entries"]}
    start = perf_counter()
    encoder, cross = gemma.LocalEncoder(), CrossEncoder()
    cold_s = perf_counter() - start
    local_timing, entries, raw_packets = {}, [], []
    for group, units in sources.items():
        case_list = sorted((i, s) for i, s in roster.items() if s.conv_id == group)
        passages = [u.text for u in units]
        queries = [s.question for _, s in case_list]
        docs, build = encoder.encode("Document", passages)
        vectors, qstats = encoder.encode("SearchQuery", queries)
        sparse = _BM25([Counter(_terms(text)) for text in passages])
        lengths = [cross.count(t + "\n") for t in passages]
        local = defaultdict(list)
        parity = Counter()
        pair_sizes = []
        all_pairs = []
        for (ident, example), vector in zip(case_list, vectors, strict=True):
            start = perf_counter()
            query = example.question
            words = set(_terms(query))
            lexical = np.zeros(len(units))
            for i, score in sparse.rank(tuple(sorted(words - STOP or words))):
                lexical[i] = score
            if lexical.max() > 0:
                lexical /= lexical.max()
            dense = docs @ vector
            base = {arm: ranks(units, lexical, dense, arm) for arm in gemma.ARMS}
            local["candidate_scoring"].append((perf_counter() - start) * 1000)
            for arm, ordered in base.items():
                golden, _, _ = pack(units, ordered, lengths, None, gemma.ARMS[arm][0], cross)
                parity[arm] += sha(golden) == compare[ident, arm]
            union = list(dict.fromkeys(i for ordered in base.values() for i in ordered[:TOP]))
            values, size, latency = cross.score(query, [passages[i] for i in union])
            logits = dict(zip(union, values, strict=True))
            local["cross_inference"].append(latency)
            pair_sizes.append(size)
            all_pairs.append(len(union))
            for arm, (byte_cap, token_cap, base_arm, apply) in ARMS.items():
                start = perf_counter()
                order = rerank(base[base_arm], logits) if apply else base[base_arm]
                packet, selected, count = pack(units, order, lengths, token_cap, byte_cap, cross)
                n = len(packet.encode())
                if n > byte_cap or (token_cap and count > token_cap):
                    raise ValueError("Reranked packet broke exact token/UTF-8 cap")
                local[arm].append((perf_counter() - start) * 1000)
                payload = reader_messages(example.reader_question, packet)
                digest = sha(payload)
                previous = reused.get((ident, digest))
                request = previous or sha([ident, payload])
                entries.append(
                    dict(
                        id=ident,
                        group=group,
                        arm=arm,
                        request=request,
                        category=example.category_name,
                        reader_sha=digest,
                        packet_sha=sha(packet),
                        bytes=n,
                        local_wordpieces=count,
                        origin="settled_exact" if previous else "new",
                        source_ids=[units[i].id for i in selected],
                    )
                )
                raw_packets.append({"request": request, "text": packet})
        local_timing[group] = {
            "gemma_document_embedding": build,
            "gemma_query_embedding": qstats,
            "local_p95_ms": {k: native.p95(v) for k, v in local.items()},
            "prior_gemma_exact_base_packet_parity": dict(parity),
            "question_count": len(case_list),
            "reranked_pairs": sum(all_pairs),
            "pair_wordpieces": sum(pair_sizes),
            "max_distinct_top_union": max(all_pairs),
        }
        print(f"{group}: packed {len(case_list)} questions", flush=True)
    private = OUT / "packets.local.json"
    campaign.write_json(private, raw_packets)
    campaign.write_json(
        OUT / "local-cost.json",
        {
            "both_models_cold_load_s": cold_s,
            "cross_device": cross.device,
            "groups": local_timing,
        },
    )
    compact.frozen(
        OUT / "freeze.json",
        {
            "design_sha": sha(lock),
            "source_proof": proof,
            "local_packet_sha": sha(raw_packets),
            "entries": entries,
            "judge_sha": sha(native.JUDGE),
            "cap_microusd": CAP,
        },
    )


def phase_data():
    lock = design()
    plan = read_json(OUT / "freeze.json")
    if plan["design_sha"] != sha(lock) or plan["judge_sha"] != sha(native.JUDGE):
        raise ValueError("Evaluation freeze changed")
    source = read_json(OUT / "packets.local.json")
    if sha(source) != plan["local_packet_sha"]:
        raise ValueError("Frozen packed turn text changed")
    roster, _, traces, controls, _ = original()
    texts = {r["request"]: r["text"] for r in source}
    jobs = {}
    for row in plan["entries"]:
        sample = roster[row["id"]]
        packet = texts[row["request"]]
        payload = reader_messages(sample.reader_question, packet)
        arm = ARMS[row["arm"]]
        if (
            sha(packet) != row["packet_sha"]
            or sha(payload) != row["reader_sha"]
            or len(packet.encode()) > arm[0]
            or (arm[1] and row["local_wordpieces"] > arm[1])
        ):
            raise ValueError("Common reader envelope differs from frozen turn packet")
        if row["origin"] == "new":
            jobs[row["request"]] = sample, payload
    return plan, jobs, traces, controls


def report(plan, jobs, traces, controls):
    grades = {r["request"]: r for r in rows(OUT / "grades.jsonl")}
    if grades.keys() != jobs.keys():
        raise ValueError("Rerank outcome roster incomplete")
    fees = defaultdict(list)
    for r in _meter_rows(campaign.DEFAULT_LEDGER, (RUN,)):
        fees[r["candidate_hash"]].append(r)
    traces.update({k: (v, fees[compact.receipt_key(k)]) for k, v in grades.items()})
    tables = {}
    for group, baseline in controls.items():
        pooled = defaultdict(list)
        for row in baseline + [r for r in plan["entries"] if r["group"] == group]:
            pooled[row["arm"]].append(row)
        metrics = {arm: stats.metrics(data, traces) for arm, data in pooled.items()}
        tables[group] = {
            "arms": {arm: v[1] for arm, v in metrics.items()},
            "paired": {
                arm: {
                    other: stats.compare(*metrics[arm], *metrics[other])
                    for other in metrics
                    if other != arm
                }
                for arm in ARMS
            },
        }
    capture = bridge.RUN
    bridge.RUN = RUN
    try:
        audit = bridge.audit_reader_receipts(jobs)
    finally:
        bridge.RUN = capture
    paid = [r for recs in fees.values() for r in recs]
    campaign.write_json(
        OUT / "result.json",
        {
            "freeze_sha": sha(plan),
            "histories": tables,
            "new_requests": len(jobs),
            "new_provider_usage": compact.usage(paid),
            "actual_microusd": sum(r["actual"] or 0 for r in paid),
            "outstanding_microusd": sum(r["held"] for r in paid if r["actual"] is None),
            "reader_receipt_audit": audit,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "acquire", "report"))
    action = parser.parse_args().phase
    if action == "prepare":
        prepare()
        return
    plan, jobs, traces, controls = phase_data()
    if action == "acquire":
        native.OUT, native.RUN, native.CAP = OUT, RUN, CAP
        native.acquire(plan, jobs)
    else:
        report(plan, jobs, traces, controls)


if __name__ == "__main__":
    main()
