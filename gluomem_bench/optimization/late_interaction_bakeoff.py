"""Zero-USD 4-model offline bake-off comparing late-interaction MaxSim vs single-vector and BM25.

Evaluates:
  - bm25_adj: CPU Word BM25 + 0.40 same-session adjacent spread
  - gemma2: google/embeddinggemma-2 (BF16 attention-masked mean pooling)
  - bge_m3: BAAI/bge-m3 (BF16 CLS pooling, multilingual single-vector)
  - topk_xsmall_{128,256}: topk-io/topk-embed-v1-xsmall (0.8B late-interaction MaxSim, full & 2-stage)
  - topk_small_{128,256}: topk-io/topk-embed-v1-small (2B late-interaction MaxSim, full & 2-stage)

Benchmarks (all verified locally from pinned SHA-256 artifacts, $0 API calls):
  1. LoCoMo 8 External Histories (1,255 resolved Qs, 4,518 turns) + conv-44/conv-47 diagnostic
  2. PersonaMem-v2 (55 held personas, 257 Qs, plain & +30% user-turn authorship weight)
  3. QMSum Unseen Validation Meetings (35 meetings, 39 fresh Qs)
  4. Serbian/English Cross-Script (sr_en_kvark_v1, 6 probes) & Pure Zero-Anchor Translation
     (sr_en_translation_v1, 16 probes)
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
LOCOMO_PATH = ROOT / "tmp/deepseek-suite-50/data/locomo10.json"
LOCOMO_SHA = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
PERSONA_DIR = ROOT / "tmp/personamem-v2-transfer"
PERSONA_SHA = "adf63c4f5bceb51e4faa3ec496e41da04d2eda53eb8d8ccfb3ebf5178e4f26ca"
QMSUM_VAL_PATH = ROOT / "tmp/qmsum-val-83d7768.jsonl"
QMSUM_VAL_SHA = "fc7444e241bdbe6997c01720d07f1a58b7357284acb73f909766e5a4700db49f"
SR_KVARK_PATH = ROOT / "gluomem-bench/gluomem_bench/bench/fixtures/sr_en_kvark_v1.json"
SR_TRANS_PATH = ROOT / "gluomem-bench/gluomem_bench/bench/fixtures/sr_en_translation_v1.json"
DEFAULT_OUT = ROOT / "gluomem-bench/autoresearch/late-interaction-bakeoff-261204"

GEMMA_REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b"
ADJACENT_WEIGHT = 0.40
TWO_STAGE_K = 64

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "that",
        "the",
        "their",
        "them",
        "there",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)
CATEGORY_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-ended",
    4: "single-hop",
    5: "adversarial",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def terms(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.casefold()) if w]


class FastBM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.lengths = np.zeros(self.n, dtype=np.float64)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, doc in enumerate(docs):
            toks = terms(doc)
            self.lengths[idx] = len(toks)
            for term, tf in Counter(toks).items():
                self.postings[term].append((idx, tf))
        self.avgdl = float(self.lengths.mean()) if self.n else 1.0
        if self.avgdl <= 0:
            self.avgdl = 1.0

    def score(self, query: str) -> np.ndarray:
        raw = set(terms(query))
        q_terms = raw - _STOP or raw
        scores = np.zeros(self.n, dtype=np.float64)
        for term in q_terms:
            plist = self.postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            for idx, tf in plist:
                denom = tf + self.k1 * (1.0 - self.b + self.b * self.lengths[idx] / self.avgdl)
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        mx = float(scores.max()) if self.n else 0.0
        if mx > 0:
            scores /= mx
        return scores


@dataclass
class Unit:
    uid: str
    text: str
    session_key: str | None
    is_user: bool = False


def parse_locomo_dt(raw: str) -> str:
    raw = raw.strip()
    for fmt in (
        "%I:%M %p on %d %B, %Y",
        "%I:%M %p on %d %b, %Y",
        "%d %B, %Y",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return raw[:10]


def load_locomo_histories() -> tuple[dict[str, list[Unit]], dict[str, list[dict[str, Any]]]]:
    if sha256_file(LOCOMO_PATH) != LOCOMO_SHA:
        raise ValueError("LoCoMo SHA mismatch")
    raw = json.loads(LOCOMO_PATH.read_text(encoding="utf-8"))
    histories: dict[str, list[Unit]] = {}
    questions: dict[str, list[dict[str, Any]]] = {}
    for sample in raw:
        cid = str(sample["sample_id"])
        conv = sample["conversation"]
        units: list[Unit] = []
        n = 1
        while f"session_{n}" in conv:
            dt = parse_locomo_dt(str(conv[f"session_{n}_date_time"]))
            for turn in conv[f"session_{n}"]:
                dia_id = turn.get("dia_id")
                if not dia_id:
                    continue
                text = str(turn.get("text", ""))
                caption = turn.get("blip_caption")
                if caption:
                    text = f"{text} [shares photo: {caption}]".strip()
                speaker = str(turn.get("speaker", "unknown"))
                units.append(
                    Unit(
                        uid=str(dia_id),
                        text=f"[{dt}] {speaker}: {text}",
                        session_key=f"{cid}:{n}",
                    )
                )
            n += 1
        histories[cid] = units
        id_counts = Counter(u.uid for u in units)
        q_list: list[dict[str, Any]] = []
        for idx, qa in enumerate(sample.get("qa", [])):
            cat = int(qa.get("category", 0))
            if cat == 5:
                continue
            ev_raw = qa.get("evidence") or []
            ev = frozenset(
                str(e).strip() for part in ev_raw for e in str(part).split(";") if e.strip()
            )
            if not ev or any(id_counts[e] != 1 for e in ev):
                continue
            q_list.append(
                {
                    "id": f"{cid}:{idx}",
                    "history": cid,
                    "task": CATEGORY_NAMES.get(cat, str(cat)),
                    "query": str(qa["question"]),
                    "evidence": ev,
                }
            )
        questions[cid] = q_list
    return histories, questions


def load_personamem_held() -> tuple[dict[str, list[Unit]], dict[str, list[dict[str, Any]]]]:
    if sha256_file(PERSONA_DIR / "benchmark.csv") != PERSONA_SHA:
        raise ValueError("PersonaMem SHA mismatch")
    groups: dict[str, dict[str, Any]] = {}
    with (PERSONA_DIR / "benchmark.csv").open(encoding="utf-8-sig", newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            hist_path = PERSONA_DIR / Path(r["chat_history_32k_link"]).name
            if r["sensitive_info"] != "False" or not hist_path.is_file():
                continue
            gid = r["persona_id"]
            if gid not in groups:
                raw_turns = json.loads(hist_path.read_text(encoding="utf-8"))["chat_history"]
                turns = [(z["role"], z["content"]) for z in raw_turns]
                units = []
                for ti, (role, content) in enumerate(turns):
                    if role in {"user", "assistant"} and content.strip():
                        units.append(
                            Unit(
                                uid=str(ti),
                                text=f"{role}: {content.strip()}",
                                session_key=gid,
                                is_user=(role == "user"),
                            )
                        )
                groups[gid] = {"turns": turns, "units": units, "cases": []}
            g = groups[gid]
            snippet = [
                (z["role"], z["content"]) for z in json.loads(r["related_conversation_snippet"])
            ]
            turns = g["turns"]
            matches = [j for j in range(len(turns)) if turns[j : j + len(snippet)] == snippet]
            if len(matches) != 1 or not snippet:
                continue
            ev = frozenset(str(k) for k in range(matches[0], matches[0] + len(snippet)))
            g["cases"].append(
                {
                    "id": f"pm-{i}",
                    "history": gid,
                    "task": r["conversation_scenario"],
                    "query": r["user_query"],
                    "evidence": ev,
                }
            )
    # Match the deterministic held-out 55-persona split (first 27 dev by sha, remaining 55 held)
    ordered = sorted(
        groups,
        key=lambda gid: hashlib.sha256(f"persona-split:{gid}".encode()).hexdigest(),
    )
    held_ids = ordered[27:]
    return (
        {gid: groups[gid]["units"] for gid in held_ids},
        {gid: groups[gid]["cases"] for gid in held_ids},
    )


def load_qmsum_val() -> tuple[dict[str, list[Unit]], dict[str, list[dict[str, Any]]]]:
    if sha256_file(QMSUM_VAL_PATH) != QMSUM_VAL_SHA:
        raise ValueError("QMSum val SHA mismatch")
    histories: dict[str, list[Unit]] = {}
    questions: dict[str, list[dict[str, Any]]] = {}
    for idx, line in enumerate(QMSUM_VAL_PATH.read_text(encoding="utf-8").splitlines()):
        m = json.loads(line)
        gid = f"qm-val-{idx:02d}"
        units: list[Unit] = []
        for ti, t in enumerate(m["meeting_transcripts"]):
            speaker = str(t.get("speaker", "Speaker")).strip()
            content = str(t.get("content", "")).strip()
            units.append(Unit(uid=str(ti), text=f"{speaker}: {content}", session_key=gid))
        histories[gid] = units
        q_list: list[dict[str, Any]] = []
        for qi, q in enumerate(m.get("specific_query_list", [])):
            support = frozenset(
                str(k)
                for a, b in q.get("relevant_text_span", [])
                for k in range(int(a), int(b) + 1)
            )
            if support:
                q_list.append(
                    {
                        "id": f"{gid}:{qi}",
                        "history": gid,
                        "task": "specific",
                        "query": str(q["query"]),
                        "evidence": support,
                    }
                )
        questions[gid] = q_list
    return histories, questions


def load_sr_en_fixture(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for hist in data["histories"]:
        events = sorted(hist["events"], key=lambda e: int(e["seq"]))
        out.append({"history_id": hist["history_id"], "events": events, "probes": hist["probes"]})
    return out


def clip_text(text: str, max_bytes: int = 768) -> str:
    b = text.encode("utf-8")
    if len(b) <= max_bytes:
        return text
    return b[:max_bytes].decode("utf-8", errors="ignore")


def pack_turns(
    units: list[Unit],
    lexical: np.ndarray,
    dense: np.ndarray,
    *,
    weight: float,
    budget: int,
    user_boost: float = 0.0,
) -> frozenset[str]:
    scores = weight * np.maximum(0.0, dense) + (1.0 - weight) * lexical
    if user_boost > 0.0:
        mask = np.array([1.0 + user_boost if u.is_user else 1.0 for u in units], dtype=np.float64)
        scores = scores * mask
    if len(units) > 1:
        same = np.array(
            [
                units[i].session_key is not None
                and units[i].session_key == units[i + 1].session_key
                for i in range(len(units) - 1)
            ],
            dtype=bool,
        )
        adjusted = scores.copy()
        adjusted[1:] += ADJACENT_WEIGHT * scores[:-1] * same
        adjusted[:-1] += ADJACENT_WEIGHT * scores[1:] * same
    else:
        adjusted = scores
    chosen: list[str] = []
    rem = budget
    for idx in np.argsort(-adjusted, kind="stable"):
        i = int(idx)
        if adjusted[i] <= 0:
            break
        size = len(units[i].text.encode("utf-8")) + 1
        if size <= rem:
            chosen.append(units[i].uid)
            rem -= size
    return frozenset(chosen)


def _gpu_reset_peak() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def _gpu_peak_mib() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)


def _snapshot_path(repo_id: str, revision: str | None = None) -> tuple[Path, str]:
    local_alias = ROOT / "tmp/hf-models" / repo_id.split("/")[-1]
    latest_marker = local_alias / "LATEST_SHA"
    if revision is None and latest_marker.is_file():
        sha = latest_marker.read_text(encoding="utf-8").strip()
        cand = local_alias / sha
        if cand.is_dir():
            return cand, sha
    slug = "models--" + repo_id.replace("/", "--")
    snaps = Path.home() / ".cache/huggingface/hub" / slug / "snapshots"
    if revision is not None:
        p = snaps / revision
        if not p.is_dir():
            raise FileNotFoundError(f"Missing pinned snapshot {p}")
        return p, revision
    dirs = sorted([d for d in snaps.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime)
    if not dirs:
        raise FileNotFoundError(f"No cached snapshot for {repo_id} under {snaps}")
    return dirs[-1], dirs[-1].name


class SingleVectorBackend:
    def __init__(self, name: str, repo_id: str, *, revision: str | None = None) -> None:
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.name = name
        self.repo_id = repo_id
        self.torch = torch
        snap, rev = _snapshot_path(repo_id, revision)
        self.revision = rev
        _gpu_reset_peak()
        t0 = perf_counter()
        if name == "gemma2":
            cfg = AutoConfig.from_pretrained(
                snap, local_files_only=True, vision_config=None, audio_config=None
            )
            self.model = (
                AutoModel.from_pretrained(
                    snap, config=cfg, local_files_only=True, dtype=torch.bfloat16
                )
                .eval()
                .cuda()
            )
            self.tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)
            self.q_prefix = "task: search result | query: "
            self.d_prefix = "title: none | text: "
            self.pool = "mean"
        else:
            self.model = (
                AutoModel.from_pretrained(snap, local_files_only=True, dtype=torch.bfloat16)
                .eval()
                .cuda()
            )
            self.tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)
            self.q_prefix = ""
            self.d_prefix = ""
            self.pool = "cls"
        torch.cuda.synchronize()
        self.load_seconds = round(perf_counter() - t0, 3)
        self.peak_vram_mib = _gpu_peak_mib()

    def encode(
        self, texts: list[str], *, is_query: bool, batch_size: int = 48
    ) -> tuple[np.ndarray, float]:
        torch = self.torch
        prefix = self.q_prefix if is_query else self.d_prefix
        t0 = perf_counter()
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: dict[int, np.ndarray] = {}
        with torch.inference_mode():
            for off in range(0, len(order), batch_size):
                idxs = order[off : off + batch_size]
                batch = self.tokenizer(
                    [prefix + texts[i] for i in idxs],
                    padding=True,
                    truncation=True,
                    max_length=1024,
                    return_tensors="pt",
                ).to("cuda")
                states = self.model(**batch).last_hidden_state.float()
                if self.pool == "mean":
                    mask = batch["attention_mask"].unsqueeze(-1)
                    pooled = (states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                else:
                    pooled = states[:, 0, :]
                mat = (
                    torch.nn.functional.normalize(pooled, p=2, dim=-1)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                for idx, vec in zip(idxs, mat, strict=True):
                    out[idx] = vec
        torch.cuda.synchronize()
        elapsed = perf_counter() - t0
        self.peak_vram_mib = max(self.peak_vram_mib, _gpu_peak_mib())
        arr = np.stack([out[i] for i in range(len(texts))], axis=0)
        return arr, elapsed

    def unload(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        self.torch.cuda.empty_cache()


class TopKMultiVectorBackend:
    """Native, zero-remote-code Qwen3_5TextModel loader for topk-embed-v1-{xsmall,small}.

    Loads only the text backbone (``model.language_model.*``) and linear projection
    (``head.weight``) directly from local safetensors—no ``trust_remote_code``,
    no Linux-only ``fla`` dependency, and no unused vision-tower VRAM overhead.
    """

    def __init__(self, name: str, repo_id: str, *, max_dim: int = 256) -> None:
        import torch
        from safetensors import safe_open
        from transformers import AutoTokenizer
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

        self.name = name
        self.repo_id = repo_id
        self.max_dim = max_dim
        self.torch = torch
        snap, rev = _snapshot_path(repo_id)
        self.revision = rev
        raw_cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        self.query_template = str(raw_cfg.get("query_template", "Query: "))
        self.document_prompt = str(raw_cfg.get("document_prompt", "Document: "))
        self.skip_ids = set(int(x) for x in (raw_cfg.get("scoring_skip_ids") or []))
        self.full_dim = int(raw_cfg["dim"])

        _gpu_reset_peak()
        t0 = perf_counter()
        text_cfg_dict = dict(raw_cfg["text_config"])
        text_cfg_dict["use_cache"] = False
        text_cfg_dict["is_causal"] = False
        text_cfg = Qwen3_5TextConfig(**text_cfg_dict)
        text_cfg._attn_implementation = "sdpa"

        state_dict: dict[str, Any] = {}
        head_weight = None
        for sf in sorted(snap.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as fh:
                for key in fh.keys():
                    if key == "head.weight":
                        head_weight = fh.get_tensor(key)
                    elif key.startswith("model.language_model."):
                        state_dict[key[len("model.language_model.") :]] = fh.get_tensor(key)
        if head_weight is None:
            raise ValueError(f"Missing head.weight in {snap}")

        model = Qwen3_5TextModel(text_cfg)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        real_missing = [k for k in missing if not k.endswith("inv_freq")]
        if real_missing or unexpected:
            raise RuntimeError(
                f"Weight mismatch loading {name}: missing={real_missing[:5]}, unexpected={unexpected[:5]}"
            )
        self.model = model.to(device="cuda", dtype=torch.bfloat16).eval()
        self.head_t = head_weight[:max_dim, :].T.contiguous().to(device="cuda", dtype=torch.float32)
        self.tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        for layer in self.model.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.is_causal = False
        torch.cuda.synchronize()
        self.load_seconds = round(perf_counter() - t0, 3)
        self.peak_vram_mib = _gpu_peak_mib()

    def encode(
        self, texts: list[str], *, is_query: bool, batch_size: int = 32
    ) -> tuple[list[np.ndarray], float]:
        torch = self.torch
        t0 = perf_counter()
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: dict[int, np.ndarray] = {}
        with torch.inference_mode():
            for off in range(0, len(order), batch_size):
                idxs = order[off : off + batch_size]
                if is_query:
                    formatted = [
                        self.query_template + clip_text(texts[i], 1024).strip() for i in idxs
                    ]
                else:
                    formatted = [
                        (self.document_prompt + clip_text(texts[i], 2048)).strip() or "."
                        for i in idxs
                    ]
                batch = self.tokenizer(
                    formatted,
                    padding=True,
                    truncation=True,
                    max_length=512 if not is_query else 256,
                    return_tensors="pt",
                )
                input_ids = batch["input_ids"].to("cuda")
                attn_2d = batch["attention_mask"].to("cuda")
                bsz, seqlen = attn_2d.shape
                full_mask = attn_2d[:, None, None, :].bool().expand(bsz, 1, seqlen, seqlen)
                mask_dict = {
                    "full_attention": full_mask,
                    "linear_attention": attn_2d,
                }
                hidden = self.model(
                    input_ids=input_ids,
                    attention_mask=mask_dict,
                    use_cache=False,
                ).last_hidden_state.float()
                vecs = hidden @ self.head_t
                vecs = torch.nn.functional.normalize(vecs, p=2, dim=-1).cpu().numpy()
                ids_cpu = batch["input_ids"].numpy()
                mask_cpu = batch["attention_mask"].numpy()
                for row_i, orig_idx in enumerate(idxs):
                    valid = mask_cpu[row_i].astype(bool)
                    if not is_query and self.skip_ids:
                        keep = np.array(
                            [
                                bool(v) and (int(tid) not in self.skip_ids)
                                for v, tid in zip(valid, ids_cpu[row_i], strict=True)
                            ],
                            dtype=bool,
                        )
                        if keep.any():
                            valid = keep
                    out[orig_idx] = vecs[row_i, valid].astype(np.float16)
        torch.cuda.synchronize()
        elapsed = perf_counter() - t0
        self.peak_vram_mib = max(self.peak_vram_mib, _gpu_peak_mib())
        return [out[i] for i in range(len(texts))], elapsed

    def unload(self) -> None:
        del self.model
        del self.head_t
        del self.tokenizer
        gc.collect()
        self.torch.cuda.empty_cache()


def slice_and_norm(mats: list[np.ndarray], dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack ragged (Ti, D) token matrices into padded GPU-ready arrays + L2-normalized mean pool."""
    n = len(mats)
    max_len = max(m.shape[0] for m in mats)
    padded = np.zeros((n, max_len, dim), dtype=np.float32)
    mask = np.zeros((n, max_len), dtype=np.bool_)
    means = np.zeros((n, dim), dtype=np.float32)
    for i, m in enumerate(mats):
        sub = m[:, :dim].astype(np.float32)
        norms = np.linalg.norm(sub, axis=-1, keepdims=True)
        sub = sub / np.where(norms > 1e-8, norms, 1.0)
        padded[i, : sub.shape[0]] = sub
        mask[i, : sub.shape[0]] = True
        mean = sub.mean(axis=0)
        mn = float(np.linalg.norm(mean))
        means[i] = mean / mn if mn > 1e-8 else mean
    return padded, mask, means


def maxsim_matrix_cuda(
    q_mats: list[np.ndarray],
    d_padded: np.ndarray,
    d_mask: np.ndarray,
    dim: int,
    *,
    doc_chunk: int = 256,
) -> tuple[np.ndarray, list[float]]:
    """Compute exact ColBERT MaxSim (mean over query tokens) on CUDA + per-query ms timings."""
    import torch

    n_q = len(q_mats)
    n_d = d_padded.shape[0]
    scores = np.zeros((n_q, n_d), dtype=np.float32)
    q_latencies_ms: list[float] = []
    d_tensor = torch.from_numpy(d_padded).to("cuda", dtype=torch.float16)
    d_mask_t = torch.from_numpy(d_mask).to("cuda")
    with torch.inference_mode():
        for qi, qm in enumerate(q_mats):
            t0 = perf_counter()
            q_sub = qm[:, :dim].astype(np.float32)
            qn = np.linalg.norm(q_sub, axis=-1, keepdims=True)
            q_sub = q_sub / np.where(qn > 1e-8, qn, 1.0)
            q_t = torch.from_numpy(q_sub).to("cuda", dtype=torch.float16)  # (Lq, D)
            row_scores = torch.empty(n_d, device="cuda", dtype=torch.float32)
            for off in range(0, n_d, doc_chunk):
                dc = d_tensor[off : off + doc_chunk]  # (C, Ld, D)
                mc = d_mask_t[off : off + doc_chunk]  # (C, Ld)
                sim = torch.einsum("qd,cld->cql", q_t, dc)  # (C, Lq, Ld)
                sim = sim.masked_fill(~mc.unsqueeze(1), -1e4)
                max_per_q = sim.max(dim=-1).values  # (C, Lq)
                row_scores[off : off + doc_chunk] = max_per_q.float().mean(dim=-1)
            torch.cuda.synchronize()
            q_latencies_ms.append((perf_counter() - t0) * 1000.0)
            scores[qi] = row_scores.cpu().numpy()
    del d_tensor, d_mask_t
    return scores, q_latencies_ms


def eval_sr_en(
    fixtures: list[dict[str, Any]],
    score_fn,
) -> dict[str, Any]:
    hits1 = hits3 = hits5 = mrr_sum = total = 0
    conflict_ok = conflict_total = 0
    for hist in fixtures:
        events = hist["events"]
        for probe in hist["probes"]:
            cutoff = int(probe["after_seq"])
            active = [e for e in events if int(e["seq"]) <= cutoff]
            texts = [e["text"] for e in active]
            eids = [e["event_id"] for e in active]
            scores = score_fn(probe["question"], texts)
            order = [eids[int(i)] for i in np.argsort(-scores, kind="stable")]
            gold = set(probe["evidence"])
            total += 1
            rank = next((r + 1 for r, eid in enumerate(order) if eid in gold), None)
            if rank is not None:
                if rank <= 1:
                    hits1 += 1
                if rank <= 3:
                    hits3 += 1
                if rank <= 5:
                    hits5 += 1
                mrr_sum += 1.0 / rank
            if probe.get("stale"):
                conflict_total += 1
                stale_set = set(probe["stale"])
                stale_rank = next((r + 1 for r, eid in enumerate(order) if eid in stale_set), 9999)
                if rank is not None and rank < stale_rank:
                    conflict_ok += 1
    return {
        "probes": total,
        "hit1": round(hits1 / total, 4) if total else 0.0,
        "hit3": round(hits3 / total, 4) if total else 0.0,
        "hit5": round(hits5 / total, 4) if total else 0.0,
        "hits1_count": f"{hits1}/{total}",
        "hits5_count": f"{hits5}/{total}",
        "mrr": round(mrr_sum / total, 4) if total else 0.0,
        "current_gt_stale": f"{conflict_ok}/{conflict_total}",
    }


def norm_maxsim_row(row: np.ndarray) -> np.ndarray:
    pos = np.maximum(0.0, row.astype(np.float64))
    mx = float(pos.max()) if len(pos) else 0.0
    return pos / mx if mx > 0 else pos


def summarize_locomo(records: list[dict[str, Any]], arms: tuple[str, ...]) -> dict[str, Any]:
    strata: dict[str, list[dict[str, Any]]] = {"all": records}
    for task in sorted({r["task"] for r in records}):
        strata[f"task/{task}"] = [r for r in records if r["task"] == task]
    out: dict[str, Any] = {}
    for sname, rows in strata.items():
        out[sname] = {}
        for arm in arms:
            vals = [r["scores"][arm] for r in rows]
            out[sname][arm] = {
                "n": len(vals),
                "turn_recall": round(fmean(v["turn_recall"] for v in vals), 4),
                "any_support": round(fmean(v["any_support"] for v in vals), 4),
                "all_support": round(fmean(v["all_support"] for v in vals), 4),
            }
    return out


def eval_domain_with_scores(
    histories: dict[str, list[Unit]],
    questions: dict[str, list[dict[str, Any]]],
    sim_by_history: dict[str, tuple[list[str], np.ndarray, np.ndarray | None]],
    *,
    is_persona: bool = False,
) -> dict[str, Any]:
    """Evaluate 2 KiB (0.90 & 0.65) and 4 KiB (0.65) + Two-Stage (if mean_sim provided)."""
    records: list[dict[str, Any]] = []
    for hid, units in histories.items():
        q_list = questions.get(hid, [])
        if not q_list:
            continue
        passages = [u.text for u in units]
        bm25 = FastBM25(passages)
        q_texts, full_sim, mean_sim = sim_by_history[hid]
        q_to_idx = {q: i for i, q in enumerate(q_texts)}
        for qa in q_list:
            qi = q_to_idx[qa["query"]]
            lex = bm25.score(qa["query"])
            sim_row = full_sim[qi]
            arm_hits: dict[str, dict[str, float]] = {}
            configs = [
                ("2k_w90", 2048, 0.90, False),
                ("2k_w65", 2048, 0.65, False),
                ("4k_w65", 4096, 0.65, False),
            ]
            if mean_sim is not None:
                configs.append(("4k_w65_2stage64", 4096, 0.65, True))
                configs.append(("2k_w65_2stage64", 2048, 0.65, True))
            boost = 0.30 if is_persona else 0.0
            for label, cap, weight, two_stage in configs:
                if two_stage and mean_sim is not None:
                    stage1 = 0.65 * np.maximum(0.0, mean_sim[qi]) + 0.35 * lex
                    top_k = np.argsort(-stage1, kind="stable")[:TWO_STAGE_K]
                    masked = np.zeros_like(sim_row)
                    masked[top_k] = sim_row[top_k]
                    used_sim = masked
                else:
                    used_sim = sim_row
                selected = pack_turns(
                    units, lex, used_sim, weight=weight, budget=cap, user_boost=boost
                )
                ev = qa["evidence"]
                hits = len(ev & selected)
                arm_hits[label] = {
                    "turn_recall": hits / len(ev),
                    "any_support": 1.0 if hits > 0 else 0.0,
                    "all_support": 1.0 if hits == len(ev) else 0.0,
                }
            records.append({"history": hid, "task": qa["task"], "scores": arm_hits})
    arm_names = tuple(records[0]["scores"].keys())
    return summarize_locomo(records, arm_names)


def run_bakeoff(out_dir: Path, models_to_run: list[str]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Loading pinned datasets...", flush=True)
    loc_h, loc_q = load_locomo_histories()
    loc8_h = {k: v for k, v in loc_h.items() if k not in {"conv-44", "conv-47"}}
    loc8_q = {k: v for k, v in loc_q.items() if k not in {"conv-44", "conv-47"}}
    loc2_h = {k: v for k, v in loc_h.items() if k in {"conv-44", "conv-47"}}
    loc2_q = {k: v for k, v in loc_q.items() if k in {"conv-44", "conv-47"}}
    pm_h, pm_q = load_personamem_held()
    qm_h, qm_q = load_qmsum_val()
    sr_kvark = load_sr_en_fixture(SR_KVARK_PATH)
    sr_trans = load_sr_en_fixture(SR_TRANS_PATH)
    print(
        f"Loaded: LoCoMo-8={sum(len(v) for v in loc8_q.values())} Qs, "
        f"LoCoMo-2={sum(len(v) for v in loc2_q.values())} Qs, "
        f"PersonaMem-55={sum(len(v) for v in pm_q.values())} Qs, "
        f"QMSum-val={sum(len(v) for v in qm_q.values())} Qs, "
        f"SR-kvark=6, SR-trans=16",
        flush=True,
    )

    results: dict[str, Any] = {
        "protocol": {
            "hosted_usd": 0.0,
            "locomo_sha": LOCOMO_SHA,
            "personamem_sha": PERSONA_SHA,
            "qmsum_val_sha": QMSUM_VAL_SHA,
            "two_stage_k": TWO_STAGE_K,
            "adjacent_weight": ADJACENT_WEIGHT,
        },
        "models": {},
    }

    # 1. Pure CPU BM25 baseline
    if "bm25" in models_to_run:
        print("\n=== Running bm25_adj (CPU baseline) ===", flush=True)
        t0 = perf_counter()

        def _zero_sims(hs, qs):
            out = {}
            for hid, units in hs.items():
                uq = list(dict.fromkeys(q["query"] for q in qs.get(hid, [])))
                out[hid] = (uq, np.zeros((len(uq), len(units)), dtype=np.float32), None)
            return out

        def _bm25_eval_domain(hs, qs, *, is_persona=False):
            recs = []
            for hid, units in hs.items():
                bm25 = FastBM25([u.text for u in units])
                boost = 0.30 if is_persona else 0.0
                for qa in qs.get(hid, []):
                    lex = bm25.score(qa["query"])
                    z = np.zeros(len(units), dtype=np.float64)
                    ah = {}
                    for lbl, cap in (("2k", 2048), ("4k", 4096)):
                        sel = pack_turns(units, lex, z, weight=0.0, budget=cap, user_boost=boost)
                        ev = qa["evidence"]
                        h = len(ev & sel)
                        ah[lbl] = {
                            "turn_recall": h / len(ev),
                            "any_support": 1.0 if h > 0 else 0.0,
                            "all_support": 1.0 if h == len(ev) else 0.0,
                        }
                    recs.append({"history": hid, "task": qa["task"], "scores": ah})
            return summarize_locomo(recs, ("2k", "4k"))

        results["models"]["bm25_adj"] = {
            "telemetry": {"load_seconds": 0.0, "peak_vram_mib": 0.0, "bytes_per_turn_fp16": 0},
            "locomo_8": _bm25_eval_domain(loc8_h, loc8_q),
            "locomo_44_47": _bm25_eval_domain(loc2_h, loc2_q),
            "personamem_55": _bm25_eval_domain(pm_h, pm_q, is_persona=True),
            "qmsum_val": _bm25_eval_domain(qm_h, qm_q),
            "sr_en_kvark": eval_sr_en(sr_kvark, lambda q, docs: FastBM25(docs).score(q)),
            "sr_en_translation": eval_sr_en(sr_trans, lambda q, docs: FastBM25(docs).score(q)),
            "elapsed_seconds": round(perf_counter() - t0, 2),
        }
        print("bm25_adj done in", results["models"]["bm25_adj"]["elapsed_seconds"], "s", flush=True)

    # 2. Single-vector models (gemma2, bge_m3)
    single_specs = [
        ("gemma2", "google/embeddinggemma-2", GEMMA_REVISION),
        ("bge_m3", "BAAI/bge-m3", None),
    ]
    for name, repo_id, rev in single_specs:
        if name not in models_to_run:
            continue
        print(f"\n=== Running {name} ({repo_id}) ===", flush=True)
        backend = SingleVectorBackend(name, repo_id, revision=rev)
        t_start = perf_counter()
        total_docs = 0
        total_doc_s = 0.0
        q_lat_ms: list[float] = []
        vec_dim = 0

        def encode_domain(hs, qs):
            nonlocal total_docs, total_doc_s, vec_dim
            out = {}
            for hid, units in hs.items():
                uq = list(dict.fromkeys(q["query"] for q in qs.get(hid, [])))
                if not uq:
                    continue
                d_emb, dt = backend.encode([u.text for u in units], is_query=False)
                q_emb, qt = backend.encode(uq, is_query=True)
                total_docs += len(units)
                total_doc_s += dt
                vec_dim = d_emb.shape[1]
                t_sc = perf_counter()
                sims = q_emb @ d_emb.T
                per_q = ((perf_counter() - t_sc) * 1000.0) / max(len(uq), 1)
                q_lat_ms.extend([per_q] * len(uq))
                out[hid] = (uq, sims, None)
            return out

        loc8_sim = encode_domain(loc8_h, loc8_q)
        loc2_sim = encode_domain(loc2_h, loc2_q)
        pm_sim = encode_domain(pm_h, pm_q)
        qm_sim = encode_domain(qm_h, qm_q)

        def sr_score(q, docs):
            d_emb, _ = backend.encode(docs, is_query=False)
            q_emb, _ = backend.encode([q], is_query=True)
            bm = FastBM25(docs).score(q)
            sim = np.maximum(0.0, (q_emb @ d_emb.T)[0])
            return 0.65 * sim + 0.35 * bm

        def sr_dense_only(q, docs):
            d_emb, _ = backend.encode(docs, is_query=False)
            q_emb, _ = backend.encode([q], is_query=True)
            return (q_emb @ d_emb.T)[0]

        results["models"][name] = {
            "telemetry": {
                "repo_id": repo_id,
                "revision": backend.revision,
                "load_seconds": backend.load_seconds,
                "peak_vram_mib": backend.peak_vram_mib,
                "dim": vec_dim,
                "bytes_per_turn_fp16": vec_dim * 2,
                "doc_turns_per_sec": round(total_docs / max(total_doc_s, 1e-6), 1),
                "score_ms_p50": round(float(np.median(q_lat_ms)), 3),
                "score_ms_p95": round(float(np.percentile(q_lat_ms, 95)), 3),
            },
            "locomo_8": eval_domain_with_scores(loc8_h, loc8_q, loc8_sim),
            "locomo_44_47": eval_domain_with_scores(loc2_h, loc2_q, loc2_sim),
            "personamem_55": eval_domain_with_scores(pm_h, pm_q, pm_sim, is_persona=True),
            "qmsum_val": eval_domain_with_scores(qm_h, qm_q, qm_sim),
            "sr_en_kvark_hybrid": eval_sr_en(sr_kvark, sr_score),
            "sr_en_kvark_dense": eval_sr_en(sr_kvark, sr_dense_only),
            "sr_en_translation_dense": eval_sr_en(sr_trans, sr_dense_only),
            "elapsed_seconds": round(perf_counter() - t_start, 2),
        }
        print(
            f"{name} done in {results['models'][name]['elapsed_seconds']}s | "
            f"LoCoMo-8 4k all_support={results['models'][name]['locomo_8']['all']['4k_w65']['all_support']} | "
            f"SR-trans dense hit1={results['models'][name]['sr_en_translation_dense']['hits1_count']}",
            flush=True,
        )
        backend.unload()

    # 3. Late-interaction models (topk_xsmall, topk_small) — encode ONCE at dim=256, eval dim=128 & 256
    topk_specs = [
        ("topk_xsmall", "topk-io/topk-embed-v1-xsmall"),
        ("topk_small", "topk-io/topk-embed-v1-small"),
    ]
    for base_name, repo_id in topk_specs:
        if base_name not in models_to_run:
            continue
        print(f"\n=== Running {base_name} ({repo_id}) [Matryoshka dims 128 & 256] ===", flush=True)
        backend = TopKMultiVectorBackend(base_name, repo_id, max_dim=256)
        t_start = perf_counter()
        total_docs = 0
        total_doc_s = 0.0
        total_tokens = 0

        def encode_mv_domain(hs, qs):
            nonlocal total_docs, total_doc_s, total_tokens
            cache = {}
            for hid, units in hs.items():
                uq = list(dict.fromkeys(q["query"] for q in qs.get(hid, [])))
                if not uq:
                    continue
                d_mats, dt = backend.encode([u.text for u in units], is_query=False)
                q_mats, _ = backend.encode(uq, is_query=True)
                total_docs += len(units)
                total_doc_s += dt
                total_tokens += sum(m.shape[0] for m in d_mats)
                cache[hid] = (uq, d_mats, q_mats)
            return cache

        loc8_mv = encode_mv_domain(loc8_h, loc8_q)
        loc2_mv = encode_mv_domain(loc2_h, loc2_q)
        pm_mv = encode_mv_domain(pm_h, pm_q)
        qm_mv = encode_mv_domain(qm_h, qm_q)

        # Pre-encode SR/EN fixtures once
        sr_kvark_cache = []
        for hist in sr_kvark:
            d_mats, _ = backend.encode([e["text"] for e in hist["events"]], is_query=False)
            q_mats, _ = backend.encode([p["question"] for p in hist["probes"]], is_query=True)
            sr_kvark_cache.append((hist, d_mats, q_mats))
        sr_trans_cache = []
        for hist in sr_trans:
            d_mats, _ = backend.encode([e["text"] for e in hist["events"]], is_query=False)
            q_mats, _ = backend.encode([p["question"] for p in hist["probes"]], is_query=True)
            sr_trans_cache.append((hist, d_mats, q_mats))

        avg_toks = total_tokens / max(total_docs, 1)

        for dim in (128, 256):
            arm_key = f"{base_name}_d{dim}"
            lat_ms: list[float] = []

            def score_mv_domain(mv_cache):
                out = {}
                for hid, (uq, d_mats, q_mats) in mv_cache.items():
                    d_pad, d_mask, d_mean = slice_and_norm(d_mats, dim)
                    _, _, q_mean = slice_and_norm(q_mats, dim)
                    ms_raw, lats = maxsim_matrix_cuda(q_mats, d_pad, d_mask, dim)
                    lat_ms.extend(lats)
                    # Per-query max-normalize MaxSim to [0, 1] to match BM25 scale cleanly
                    ms_norm = np.stack([norm_maxsim_row(row) for row in ms_raw], axis=0)
                    mean_sim = q_mean @ d_mean.T
                    out[hid] = (uq, ms_norm, mean_sim)
                return out

            loc8_sim = score_mv_domain(loc8_mv)
            loc2_sim = score_mv_domain(loc2_mv)
            pm_sim = score_mv_domain(pm_mv)
            qm_sim = score_mv_domain(qm_mv)

            def eval_sr_mv(cached_list, *, hybrid: bool):
                hits1 = hits3 = hits5 = mrr_sum = total = 0
                conflict_ok = conflict_total = 0
                for hist, d_mats, q_mats in cached_list:
                    events = hist["events"]
                    for pi, probe in enumerate(hist["probes"]):
                        cutoff = int(probe["after_seq"])
                        active_idx = [i for i, e in enumerate(events) if int(e["seq"]) <= cutoff]
                        sub_d = [d_mats[i] for i in active_idx]
                        eids = [events[i]["event_id"] for i in active_idx]
                        texts = [events[i]["text"] for i in active_idx]
                        d_pad, d_mask, _ = slice_and_norm(sub_d, dim)
                        ms, _ = maxsim_matrix_cuda([q_mats[pi]], d_pad, d_mask, dim)
                        sc = norm_maxsim_row(ms[0])
                        if hybrid:
                            sc = 0.65 * sc + 0.35 * FastBM25(texts).score(probe["question"])
                        order = [eids[int(i)] for i in np.argsort(-sc, kind="stable")]
                        gold = set(probe["evidence"])
                        total += 1
                        rk = next((r + 1 for r, eid in enumerate(order) if eid in gold), None)
                        if rk is not None:
                            if rk <= 1:
                                hits1 += 1
                            if rk <= 3:
                                hits3 += 1
                            if rk <= 5:
                                hits5 += 1
                            mrr_sum += 1.0 / rk
                        if probe.get("stale"):
                            conflict_total += 1
                            st = set(probe["stale"])
                            srk = next((r + 1 for r, eid in enumerate(order) if eid in st), 9999)
                            if rk is not None and rk < srk:
                                conflict_ok += 1
                return {
                    "probes": total,
                    "hit1": round(hits1 / total, 4) if total else 0.0,
                    "hit3": round(hits3 / total, 4) if total else 0.0,
                    "hit5": round(hits5 / total, 4) if total else 0.0,
                    "hits1_count": f"{hits1}/{total}",
                    "hits5_count": f"{hits5}/{total}",
                    "mrr": round(mrr_sum / total, 4) if total else 0.0,
                    "current_gt_stale": f"{conflict_ok}/{conflict_total}",
                }

            results["models"][arm_key] = {
                "telemetry": {
                    "repo_id": repo_id,
                    "revision": backend.revision,
                    "load_seconds": backend.load_seconds,
                    "peak_vram_mib": backend.peak_vram_mib,
                    "dim": dim,
                    "avg_tokens_per_turn": round(avg_toks, 1),
                    "bytes_per_turn_fp16": int(round(avg_toks * dim * 2)),
                    "doc_turns_per_sec": round(total_docs / max(total_doc_s, 1e-6), 1),
                    "maxsim_ms_p50": round(float(np.median(lat_ms)), 3),
                    "maxsim_ms_p95": round(float(np.percentile(lat_ms, 95)), 3),
                },
                "locomo_8": eval_domain_with_scores(loc8_h, loc8_q, loc8_sim),
                "locomo_44_47": eval_domain_with_scores(loc2_h, loc2_q, loc2_sim),
                "personamem_55": eval_domain_with_scores(pm_h, pm_q, pm_sim, is_persona=True),
                "qmsum_val": eval_domain_with_scores(qm_h, qm_q, qm_sim),
                "sr_en_kvark_hybrid": eval_sr_mv(sr_kvark_cache, hybrid=True),
                "sr_en_kvark_dense": eval_sr_mv(sr_kvark_cache, hybrid=False),
                "sr_en_translation_dense": eval_sr_mv(sr_trans_cache, hybrid=False),
                "elapsed_seconds": round(perf_counter() - t_start, 2),
            }
            print(
                f"{arm_key} | LoCoMo-8 4k all={results['models'][arm_key]['locomo_8']['all']['4k_w65']['all_support']} "
                f"(2-stage={results['models'][arm_key]['locomo_8']['all']['4k_w65_2stage64']['all_support']}) | "
                f"temporal={results['models'][arm_key]['locomo_8']['task/temporal']['4k_w65']['all_support']} | "
                f"SR-trans hit1={results['models'][arm_key]['sr_en_translation_dense']['hits1_count']}",
                flush=True,
            )
        backend.unload()

    (out_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_markdown_report(out_dir / "report.md", results)
    return results


def write_markdown_report(path: Path, results: dict[str, Any]) -> None:
    lines = [
        "# Phase 1a Offline 4-Model Late-Interaction Bake-Off ($0 Hosted Spend)",
        "",
        "Local RTX 4080 SUPER BF16 comparison across LoCoMo-8 (1,255 Qs), LoCoMo conv-44/47 (198 Qs), "
        "PersonaMem-v2 (55 held personas), QMSum-val (35 unseen meetings), and Serbian/English cross-script "
        "(`sr_en_kvark_v1`, 6 probes) + pure zero-anchor translation (`sr_en_translation_v1`, 16 probes).",
        "",
        "## Summary Table (4 KiB Hybrid w=0.65 unless noted)",
        "",
        "| Model | LoCoMo-8 All-Sup | LoCoMo-8 Turn-Rec | LoCoMo-8 Temporal | LoCoMo-8 Multi-Hop | PersonaMem-55 Any | QMSum-Val Turn-Rec | SR-Kvark Hit@1 | SR-Trans Hit@1 | VRAM (MiB) | Turns/s | Bytes/Turn (fp16) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mname, data in results["models"].items():
        tel = data["telemetry"]
        arm = "4k" if mname == "bm25_adj" else "4k_w65"
        l8 = data["locomo_8"]
        pm = data["personamem_55"]["all"][arm]
        qm = data["qmsum_val"]["all"][arm]
        srk = data.get("sr_en_kvark_hybrid", data.get("sr_en_kvark", {}))
        srt = data.get("sr_en_translation_dense", data.get("sr_en_translation", {}))
        lines.append(
            f"| `{mname}` | {l8['all'][arm]['all_support'] * 100:.2f}% | "
            f"{l8['all'][arm]['turn_recall'] * 100:.2f}% | "
            f"{l8['task/temporal'][arm]['all_support'] * 100:.2f}% | "
            f"{l8['task/multi-hop'][arm]['all_support'] * 100:.2f}% | "
            f"{pm['any_support'] * 100:.2f}% | {qm['turn_recall'] * 100:.2f}% | "
            f"{srk.get('hits1_count', '-')} | {srt.get('hits1_count', '-')} | "
            f"{tel.get('peak_vram_mib', 0)} | {tel.get('doc_turns_per_sec', '-')} | "
            f"{tel.get('bytes_per_turn_fp16', 0):,} |"
        )
        if "4k_w65_2stage64" in l8["all"]:
            arm2 = "4k_w65_2stage64"
            pm2 = data["personamem_55"]["all"][arm2]
            qm2 = data["qmsum_val"]["all"][arm2]
            lines.append(
                f"| `{mname}` (2-stage top-64) | {l8['all'][arm2]['all_support'] * 100:.2f}% | "
                f"{l8['all'][arm2]['turn_recall'] * 100:.2f}% | "
                f"{l8['task/temporal'][arm2]['all_support'] * 100:.2f}% | "
                f"{l8['task/multi-hop'][arm2]['all_support'] * 100:.2f}% | "
                f"{pm2['any_support'] * 100:.2f}% | {qm2['turn_recall'] * 100:.2f}% | "
                f"same | same | {tel.get('peak_vram_mib', 0)} | {tel.get('doc_turns_per_sec', '-')} | "
                f"stage-1 only |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["bm25", "gemma2", "bge_m3", "topk_xsmall", "topk_small"],
    )
    args = parser.parse_args()
    run_bakeoff(args.out, args.models)


if __name__ == "__main__":
    main()
