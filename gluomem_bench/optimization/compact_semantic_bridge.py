"""Transfer two frozen EmbeddingGemma2/full-turn policies to the LoCoMo bridge."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from gluomem_bench.bench.suite_campaign import reader_messages

from . import campaign, decision_reader
from . import compact_encoder as encoder
from . import compact_sdk_comparison as sdk
from . import compact_write_card_answers as archive
from . import compact_write_cards as cards
from . import scale_native_bridge as bridge
from . import scale_native_replay as native
from . import scaled_rank as rank
from .chrono_reader import read_json, rows, sha
from .conversation_transfer import STOP
from .multitask_search import _BM25, _terms
from .scaled_campaign_report import _meter_rows

OUT = sdk.OUT.parent / "semantic-bridge"
RUN = "dec03-compact-semantic-bridge-v1"
CAP = 800_000
GROUPS = {"conv-44": 48, "conv-47": 150}
ARMS = {"gemma_hybrid_2048": (2048, 0.9), "gemma_hybrid_4096": (4096, 0.65)}
ADJACENT = 0.4


def freeze_design():
    OUT.mkdir(parents=True, exist_ok=True)
    product = sdk.SOURCE / "packet-freeze.json"
    selected = read_json(encoder.OUT / "selection.json")
    if selected["winner"] != [1.0, 0.9, 0.4, 0]:
        raise ValueError("Previously selected encoder policy differs")
    design = {
        "implementation_sha": decision_reader.digest_file(Path(__file__)),
        "encoder_selection_sha": sha(selected),
        "encoder_revision": encoder.REVISION,
        "pinned_source_sha": native.DATASET_HASH,
        "scope_proof_sha": bridge.file_sha(product),
        "questions": GROUPS,
        "policies": {
            arm: dict(bytes=cap, dense=weight, sparse=round(1 - weight, 2), adjacent=ADJACENT)
            for arm, (cap, weight) in ARMS.items()
        },
        "read_contract": (
            "original reader_question, common DeepSeek 512 reader and 256 strict judge"
        ),
        "source_contract": (
            "explicit active public turn admission with speaker/date; "
            "conv47 is an alternate reconstruction"
        ),
        "packing": (
            "whole verified turns, max-normalized BM25 plus nonnegative cosine, "
            "adjacent same-session spread, source order"
        ),
        "model": campaign.STUDENT,
        "collection": "deny",
        "cap_micros": CAP,
        "scope": "previously scored two histories, no policy fitting or answer-dependent retrieval",
    }
    sdk.frozen(OUT / "design.json", design)
    return design


def pack(units, sizes, lexical, dense, *, weight, budget):
    scores = weight * np.maximum(0, dense) + (1 - weight) * lexical
    sessions = [unit.session_id for unit in units]
    same_session = np.array(
        [x is not None and x == y for x, y in zip(sessions[:-1], sessions[1:], strict=True)]
    )
    rank_scores = scores.copy()
    rank_scores[1:] += ADJACENT * scores[:-1] * same_session
    rank_scores[:-1] += ADJACENT * scores[1:] * same_session
    chosen = []
    for index in np.argsort(-rank_scores, kind="stable"):
        index = int(index)
        if rank_scores[index] <= 0:
            break
        if sizes[index] <= budget:
            chosen.append(index)
            budget -= sizes[index]
    indices = sorted(chosen)
    return "".join(units[index].text + "\n" for index in indices), indices


class LocalEncoder:
    def __init__(self):
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("The frozen encoder requires local BF16 CUDA")
        root = Path.home() / ".cache/huggingface/hub/models--google--embeddinggemma-2/snapshots"
        snapshot = root / encoder.REVISION
        cfg = AutoConfig.from_pretrained(
            snapshot, local_files_only=True, vision_config=None, audio_config=None
        )
        self.torch = torch
        self.model = (
            AutoModel.from_pretrained(
                snapshot, config=cfg, local_files_only=True, dtype=torch.bfloat16
            )
            .eval()
            .cuda()
        )
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.prompts = read_json(snapshot / "config_sentence_transformers.json")["prompts"]
        pooling = read_json(snapshot / "1_Pooling/config.json")
        if pooling["pooling_mode"] != "mean" or not pooling["include_prompt"]:
            raise ValueError("Original encoder pooling contract differs")

    def encode(self, role, strings):
        start = perf_counter()
        torch = self.torch
        order = sorted(range(len(strings)), key=lambda index: len(strings[index]))
        vectors = np.empty((len(strings), 768), dtype=np.float32)
        sizes = {}
        with torch.inference_mode():
            for offset in range(0, len(order), 48):
                ids = order[offset : offset + 48]
                batch = self.tokenizer(
                    [self.prompts[role] + strings[i] for i in ids],
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                ).to("cuda")
                mask = batch["attention_mask"]
                states = self.model(**batch).last_hidden_state.float()
                mean = (states * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
                vectors[ids] = torch.nn.functional.normalize(mean).cpu().numpy()
                sizes.update(zip(ids, mask.sum(dim=1).cpu().tolist(), strict=True))
        if not np.isfinite(vectors).all() or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1, atol=1e-4
        ):
            raise ValueError("Local embeddings are not finite unit vectors")
        return vectors, dict(
            seconds=perf_counter() - start,
            total_tokens=sum(sizes.values()),
            max_tokens=max(sizes.values()),
            items=len(strings),
        )


def reconstruct():
    sources = cards.source_only()
    _, histories, _, scrubbed, proof47 = bridge.archive47()
    _, proof44 = bridge.archive44(histories["conv-44"])
    comparison = read_json(sdk.SOURCE / "packet-freeze.json")["groups"]
    audited = {}
    for group in GROUPS:
        scope = comparison[group]
        if not scope["explicit_admission_only"] or not scope["exact_persisted_store"]:
            raise ValueError("Public turns lack explicit source-admission provenance")
        units = rank._dated(sources[group])
        if any(unit.timestamp is None or not unit.session_id for unit in units):
            raise ValueError("Expected dated input in admitted native source")
        audited[group] = {
            "units": len(units),
            "active_source_sha": sha([(u.id, u.text) for u in units]),
            "product_admission": {k: scope[k] for k in ("scope", "page_count", "write_sha")},
            "original_reconstruction": proof44 if group == "conv-44" else proof47,
            "recreated_scrubbed_original_turns": sum(u.session_id in scrubbed for u in units),
        }
    return {group: rank._dated(units) for group, units in sources.items()}, audited, scrubbed


def controls_and_roster():
    roster, reuse, traces, _, controls = archive.previous()
    for phase, (group, n, _) in sdk.PHASES.items():
        plan = read_json(sdk.OUT / f"{phase}-freeze.json")
        if len([s for s in roster.values() if s.conv_id == group]) != n:
            raise ValueError("Unexpected archived LoCoMo roster")
        names = {
            "native_character",
            "native_character_2048",
            "compact_native",
            "compact_native_2048",
        }
        controls[group].extend(row for row in plan["entries"] if row["arm"] in names)
    return roster, reuse, traces, controls


def prepare():
    design = freeze_design()
    sources, proofs, scrubbed = reconstruct()
    roster, reuse, _, _ = controls_and_roster()
    model = LocalEncoder()
    dispatch, packet_data, stats = [], [], {}
    for group, units in sources.items():
        examples = sorted(
            [(ident, sample) for ident, sample in roster.items() if sample.conv_id == group]
        )
        passages = [u.text for u in units]
        sizes = [len(text.encode()) + 1 for text in passages]
        docs, doc_stats = model.encode("Document", passages)
        queries, query_stats = model.encode(
            "SearchQuery", [sample.question for _, sample in examples]
        )
        bm25 = _BM25([Counter(_terms(text)) for text in passages])
        timings = defaultdict(list)
        for (ident, sample), vector in zip(examples, queries, strict=True):
            start = perf_counter()
            words = set(_terms(sample.question))
            lex = np.zeros(len(units))
            for i, score in bm25.rank(tuple(sorted(words - STOP or words))):
                lex[i] = score
            if lex.max() > 0:
                lex /= lex.max()
            dense = docs @ vector
            query_ms = (perf_counter() - start) * 1000
            for arm, (cap, weight) in ARMS.items():
                start = perf_counter()
                text, selected = pack(units, sizes, lex, dense, weight=weight, budget=cap)
                if len(text.encode()) > cap:
                    raise ValueError("Semantic packet exceeded approved evidence cap")
                payload = reader_messages(sample.reader_question, text)
                message_digest = sha(payload)
                completed = reuse.get((ident, message_digest))
                request = completed or sha(["semantic-bridge", ident, payload])
                dispatch.append(
                    dict(
                        id=ident,
                        group=group,
                        arm=arm,
                        category=sample.category_name,
                        request=request,
                        reader_sha=message_digest,
                        bytes=len(text.encode()),
                        packet_sha=sha(text),
                        origin="settled_exact" if completed else "new",
                        unit_ids=[units[i].id for i in selected],
                        rebuilt_turns=sum(units[i].session_id in scrubbed for i in selected),
                    )
                )
                packet_data.append(dict(request=request, text=text))
                timings[arm].append(query_ms + (perf_counter() - start) * 1000)
        stats[group] = dict(
            docs=doc_stats,
            queries=query_stats,
            batch_query_embed_ms_per_item=query_stats["seconds"] * 1000 / len(examples),
            local_cpu_p95_ms={arm: native.p95(vals) for arm, vals in timings.items()},
        )
        print("packed", group, len(examples), flush=True)
    private = sdk.OUT.parents[2].parent / "tmp/compact-semantic-bridge"
    private.mkdir(parents=True, exist_ok=True)
    campaign.write_json(private / "packets.json", packet_data)
    campaign.write_json(OUT / "reconstruction.json", proofs)
    campaign.write_json(OUT / "local-cost.json", stats)
    plan = dict(
        design_sha=sha(design),
        entries=dispatch,
        source_proof_sha=sha(proofs),
        local_packet_hash=sha(packet_data),
        judge_sha=sha(native.JUDGE),
        cap=CAP,
    )
    sdk.frozen(OUT / "dispatch.json", plan)


def settled():
    design = freeze_design()
    plan = read_json(OUT / "dispatch.json")
    if plan["design_sha"] != sha(design) or plan["judge_sha"] != sha(native.JUDGE):
        raise ValueError("Frozen reader contract differs")
    private = sdk.OUT.parents[2].parent / "tmp/compact-semantic-bridge"
    records = read_json(private / "packets.json")
    if sha(records) != plan["local_packet_hash"]:
        raise ValueError("Frozen local packets changed")
    texts = {r["request"]: r["text"] for r in records}
    roster, _, traces, controls = controls_and_roster()
    jobs = {}
    for row in plan["entries"]:
        request = row["request"]
        text = texts[request]
        payload = reader_messages(roster[row["id"]].reader_question, text)
        if (
            sha(text) != row["packet_sha"]
            or sha(payload) != row["reader_sha"]
            or len(text.encode()) > ARMS[row["arm"]][0]
        ):
            raise ValueError("Frozen eligible packet or message differs")
        if row["origin"] == "new":
            jobs[request] = roster[row["id"]], payload
    return plan, jobs, traces, controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "live"))
    phase = parser.parse_args().phase
    if phase == "prepare":
        prepare()
        return
    plan, jobs, traces, controls = settled()
    native.OUT, native.RUN, native.CAP = OUT, RUN, CAP
    bridge.RUN = RUN
    try:
        native.acquire(plan, jobs)
    finally:
        campaign.write_json(
            OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )
    paid = defaultdict(list)
    for receipt in _meter_rows(campaign.DEFAULT_LEDGER, (RUN,)):
        paid[receipt["candidate_hash"]].append(receipt)
    new = {r["request"]: r for r in rows(OUT / "grades.jsonl")}
    if new.keys() != jobs.keys():
        raise ValueError("Semantic roster did not complete")
    receipt_audit = bridge.audit_reader_receipts(jobs)
    traces.update({sig: (grade, paid[sdk.receipt_key(sig)]) for sig, grade in new.items()})
    report = {}
    all_rows = []
    for group in GROUPS:
        partitions = defaultdict(list)
        for row in controls[group] + plan["entries"]:
            if row.get("group", group) == group:
                partitions[row["arm"]].append(row)
        arm_scores, arm_data = {}, {}
        for arm, records in partitions.items():
            arm_data[arm], arm_scores[arm] = archive.metrics(records, traces)
            all_rows.extend({"group": group, "arm": arm, **row} for row in arm_data[arm].values())
        comparisons = {
            arm: {
                other: archive.compare(arm_data[arm], arm_scores[arm], data, arm_scores[other])
                for other, data in arm_data.items()
                if other != arm
            }
            for arm in ARMS
        }
        report[group] = {"arms": arm_scores, "compared": comparisons}
    campaign.write_json(OUT / "scores.json", all_rows)
    campaign.write_json(
        OUT / "results.json",
        {
            "groups": report,
            "new_requests": len(new),
            "receipt_audit": receipt_audit,
            "dispatch_sha": sha(plan),
        },
    )


if __name__ == "__main__":
    main()
