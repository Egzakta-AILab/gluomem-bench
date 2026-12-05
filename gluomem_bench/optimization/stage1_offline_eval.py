"""Stage-1 multi-benchmark offline evaluator & SkyDiscover seed harness ($0 API calls).

Builds a frozen per-encoder feature cache (BM25, date-anchored BM25, char n-gram BM25,
encoder similarity, entities, session/user flags, query intent) and evaluates any
candidate retrieval+packing policy in <3 seconds across:
  - LoCoMo-8 external histories (1,256 Qs: single-hop, multi-hop, temporal, open-ended)
  - PersonaMem-v2 held personas (257 Qs, 55 personas)
  - QMSum unseen validation meetings (237 specific Qs, 35 meetings)
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from collections import Counter
from datetime import date
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any, Callable

import numpy as np

from gluomem_bench.optimization.late_interaction_bakeoff import (
    ADJACENT_WEIGHT,
    GEMMA_REVISION,
    FastBM25,
    SingleVectorBackend,
    TopKMultiVectorBackend,
    Unit,
    load_locomo_histories,
    load_personamem_held,
    load_qmsum_val,
    maxsim_matrix_cuda,
    norm_maxsim_row,
    slice_and_norm,
)
from gluomem_bench.optimization.stage1_retrieval_primitives import (
    QueryIntent,
    entity_bridge_scores,
    extract_entities,
    extract_resolved_dates,
    parse_query_intent,
    submodular_pack,
)

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "tmp/stage1-feature-cache"
_DATE_PREFIX_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2})\]")


def _anchor_date(text: str) -> date | None:
    m = _DATE_PREFIX_RE.match(text)
    if not m:
        return None
    try:
        return date.fromisoformat(m.group(1))
    except ValueError:
        return None


class CharNGramBM25:
    """Fast character 3/4-gram BM25 over turn texts (captures morphology & exact IDs)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n = len(docs)
        self.lengths = np.zeros(self.n, dtype=np.float64)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for idx, doc in enumerate(docs):
            grams = self._grams(doc)
            self.lengths[idx] = len(grams)
            for g, tf in Counter(grams).items():
                self.postings.setdefault(g, []).append((idx, tf))
        self.avgdl = float(self.lengths.mean()) if self.n else 1.0
        if self.avgdl <= 0:
            self.avgdl = 1.0

    @staticmethod
    def _grams(text: str) -> list[str]:
        low = " " + " ".join(text.casefold().split()) + " "
        if len(low) < 4:
            return [low]
        out: list[str] = []
        # 4-grams give strong morphological precision while staying fast
        for i in range(len(low) - 3):
            out.append(low[i : i + 4])
        return out

    def score(self, query: str) -> np.ndarray:
        q_grams = set(self._grams(query))
        scores = np.zeros(self.n, dtype=np.float64)
        n = self.n
        for g in q_grams:
            plist = self.postings.get(g)
            if not plist or len(plist) > n * 0.65:
                continue
            df = len(plist)
            idf = float(np.log(1.0 + (n - df + 0.5) / (df + 0.5)))
            for idx, tf in plist:
                denom = tf + self.k1 * (1.0 - self.b + self.b * self.lengths[idx] / self.avgdl)
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        mx = float(scores.max()) if n else 0.0
        if mx > 0:
            scores /= mx
        return scores


def _build_domain_features(
    histories: dict[str, list[Unit]],
    questions: dict[str, list[dict[str, Any]]],
    sim_by_history: dict[str, tuple[list[str], np.ndarray]],
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for hid, units in histories.items():
        q_list = questions.get(hid, [])
        if not q_list:
            continue
        texts = [u.text for u in units]
        dated_texts = []
        for t in texts:
            anc = _anchor_date(t)
            resolved = extract_resolved_dates(t, anc)
            dated_texts.append(f"{t} {' '.join(resolved)}" if resolved else t)
        bm25_raw = FastBM25(texts)
        bm25_dated = FastBM25(dated_texts)
        char_bm25 = CharNGramBM25(dated_texts)
        sizes = np.array([len(t.encode("utf-8")) + 1 for t in texts], dtype=np.int32)
        uids = [u.uid for u in units]
        session_keys = [u.session_key for u in units]
        is_user = np.array([u.is_user for u in units], dtype=np.bool_)
        unit_entities = [extract_entities(t) for t in texts]
        q_texts, sim_mat = sim_by_history[hid]
        q_idx = {q: i for i, q in enumerate(q_texts)}
        # Deduplicate per-query feature arrays cleanly
        hist_bundle = {
            "history": hid,
            "uids": uids,
            "sizes": sizes,
            "session_keys": session_keys,
            "is_user": is_user,
            "unit_entities": unit_entities,
            "queries": [],
        }
        for qa in q_list:
            q = qa["query"]
            qi = q_idx[q]
            hist_bundle["queries"].append(
                {
                    "id": qa["id"],
                    "task": qa["task"],
                    "query": q,
                    "intent": parse_query_intent(q),
                    "evidence": qa["evidence"],
                    "lex": bm25_raw.score(q).astype(np.float32),
                    "lex_dated": bm25_dated.score(q).astype(np.float32),
                    "char": char_bm25.score(q).astype(np.float32),
                    "sem": sim_mat[qi].astype(np.float32),
                }
            )
        cases.append(hist_bundle)
    return cases


def build_or_load_cache(encoder_name: str, *, force: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"stage1_{encoder_name}.pkl"
    if cache_path.is_file() and not force:
        with cache_path.open("rb") as fh:
            return pickle.load(fh)

    print(f"Building Stage-1 feature cache for {encoder_name}...", flush=True)
    loc_h, loc_q = load_locomo_histories()
    loc8_h = {k: v for k, v in loc_h.items() if k not in {"conv-44", "conv-47"}}
    loc8_q = {k: v for k, v in loc_q.items() if k not in {"conv-44", "conv-47"}}
    pm_h, pm_q = load_personamem_held()
    qm_h, qm_q = load_qmsum_val()

    def encode_all() -> tuple[dict, dict, dict]:
        if encoder_name in ("gemma2", "bge_m3"):
            repo = "google/embeddinggemma-2" if encoder_name == "gemma2" else "BAAI/bge-m3"
            rev = GEMMA_REVISION if encoder_name == "gemma2" else None
            be = SingleVectorBackend(encoder_name, repo, revision=rev)
            res = []
            for hs, qs in ((loc8_h, loc8_q), (pm_h, pm_q), (qm_h, qm_q)):
                d = {}
                for hid, units in hs.items():
                    uq = list(dict.fromkeys(q["query"] for q in qs.get(hid, [])))
                    if not uq:
                        continue
                    de, _ = be.encode([u.text for u in units], is_query=False)
                    qe, _ = be.encode(uq, is_query=True)
                    d[hid] = (uq, np.maximum(0.0, qe @ de.T))
                res.append(d)
            be.unload()
            return res[0], res[1], res[2]
        if encoder_name.startswith(("topk_xsmall", "topk_small")):
            dim = 256 if encoder_name.endswith("256") else 128
            repo = (
                "topk-io/topk-embed-v1-small"
                if encoder_name.startswith("topk_small")
                else "topk-io/topk-embed-v1-xsmall"
            )
            be = TopKMultiVectorBackend(encoder_name, repo, max_dim=dim)
            res = []
            for hs, qs in ((loc8_h, loc8_q), (pm_h, pm_q), (qm_h, qm_q)):
                d = {}
                for hid, units in hs.items():
                    uq = list(dict.fromkeys(q["query"] for q in qs.get(hid, [])))
                    if not uq:
                        continue
                    dm, _ = be.encode([u.text for u in units], is_query=False)
                    qm, _ = be.encode(uq, is_query=True)
                    dp, dmask, _ = slice_and_norm(dm, dim)
                    ms, _ = maxsim_matrix_cuda(qm, dp, dmask, dim)
                    d[hid] = (uq, np.stack([norm_maxsim_row(r) for r in ms], axis=0))
                res.append(d)
            be.unload()
            return res[0], res[1], res[2]
        raise ValueError(f"Unsupported encoder {encoder_name}")

    l8_s, pm_s, qm_s = encode_all()
    bundle = {
        "encoder": encoder_name,
        "locomo_8": _build_domain_features(loc8_h, loc8_q, l8_s),
        "personamem_55": _build_domain_features(pm_h, pm_q, pm_s),
        "qmsum_val": _build_domain_features(qm_h, qm_q, qm_s),
    }
    with cache_path.open("wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved cache to {cache_path}", flush=True)
    return bundle


# ---------------------------------------------------------------------------
# Candidate Policies (Baseline vs Seed v2 — exact interface for SkyDiscover!)
# ---------------------------------------------------------------------------


def policy_baseline_greedy(
    domain: str,
    intent: QueryIntent,
    lex: np.ndarray,
    lex_dated: np.ndarray,
    char_s: np.ndarray,
    sem: np.ndarray,
    sizes: np.ndarray,
    unit_entities: list[frozenset[str]],
    session_keys: list[str | None],
    is_user: np.ndarray,
    budget: int,
) -> list[int]:
    """Current shipped GluoMem semantic_transcript.py algorithm."""
    w = 0.90 if budget <= 2048 else 0.65
    scores = w * np.maximum(0.0, sem.astype(np.float64)) + (1.0 - w) * lex.astype(np.float64)
    if domain == "personamem_55":
        scores = scores * np.where(is_user, 1.30, 1.0)
    if len(scores) > 1:
        same = np.array(
            [
                session_keys[i] is not None and session_keys[i] == session_keys[i + 1]
                for i in range(len(scores) - 1)
            ],
            dtype=bool,
        )
        adj = scores.copy()
        adj[1:] += ADJACENT_WEIGHT * scores[:-1] * same
        adj[:-1] += ADJACENT_WEIGHT * scores[1:] * same
    else:
        adj = scores
    chosen: list[int] = []
    rem = budget
    for idx in np.argsort(-adj, kind="stable"):
        i = int(idx)
        if adj[i] <= 0:
            break
        sz = int(sizes[i])
        if sz <= rem:
            chosen.append(i)
            rem -= sz
    chosen.sort()
    return chosen


def policy_seed_v2(
    domain: str,
    intent: QueryIntent,
    lex: np.ndarray,
    lex_dated: np.ndarray,
    char_s: np.ndarray,
    sem: np.ndarray,
    sizes: np.ndarray,
    unit_entities: list[frozenset[str]],
    session_keys: list[str | None],
    is_user: np.ndarray,
    budget: int,
) -> list[int]:
    """Verified Zero-LLM Seed v2: date-anchored BM25 + intent temporal boost + char 4-gram + long-turn density."""
    s_sem = np.maximum(0.0, sem.astype(np.float64))
    s_lex = lex_dated.astype(np.float64)
    s_char = char_s.astype(np.float64)

    w = 0.90 if budget <= 2048 else 0.65
    if intent.is_temporal:
        w = max(0.35, w - 0.30)
    w_char = 0.28
    w_l = (1.0 - w) * (1.0 - w_char)
    w_c = (1.0 - w) * w_char
    scores = w * s_sem + w_l * s_lex + w_c * s_char

    if (intent.is_preference or domain == "personamem_55") and is_user.any():
        scores = scores * np.where(is_user, 1.30, 1.0)

    if len(scores) > 1:
        same = np.array(
            [
                session_keys[i] is not None and session_keys[i] == session_keys[i + 1]
                for i in range(len(scores) - 1)
            ],
            dtype=bool,
        )
        adj = scores.copy()
        adj[1:] += ADJACENT_WEIGHT * scores[:-1] * same
        adj[:-1] += ADJACENT_WEIGHT * scores[1:] * same
    else:
        adj = scores

    # Penalize oversized turns (>360 B) only at 4 KiB+ so short LoCoMo turns stay intact
    # while long PersonaMem/QMSum monologues don't crowd out distinct evidence.
    if budget > 2048:
        ratio = np.maximum(1.0, sizes.astype(np.float64) / 360.0)
        adj = adj / np.power(ratio, 0.25)

    chosen: list[int] = []
    rem = budget
    for idx in np.argsort(-adj, kind="stable"):
        i = int(idx)
        if adj[i] <= 0:
            break
        sz = int(sizes[i])
        if sz <= rem:
            chosen.append(i)
            rem -= sz
    chosen.sort()
    return chosen


def evaluate_policy(
    bundle: dict[str, Any],
    policy_fn: Callable[..., list[int]],
    *,
    budget: int = 4096,
) -> dict[str, Any]:
    t0 = perf_counter()
    latencies_ms: list[float] = []
    out: dict[str, Any] = {}

    for domain in ("locomo_8", "personamem_55", "qmsum_val"):
        by_task: dict[str, list[tuple[float, float, float]]] = {}
        all_rows: list[tuple[float, float, float]] = []
        for hb in bundle[domain]:
            uids = hb["uids"]
            sizes = hb["sizes"]
            skeys = hb["session_keys"]
            is_u = hb["is_user"]
            uents = hb["unit_entities"]
            for q in hb["queries"]:
                ts = perf_counter()
                idxs = policy_fn(
                    domain,
                    q["intent"],
                    q["lex"],
                    q["lex_dated"],
                    q["char"],
                    q["sem"],
                    sizes,
                    uents,
                    skeys,
                    is_u,
                    budget,
                )
                latencies_ms.append((perf_counter() - ts) * 1000.0)
                sel = frozenset(uids[i] for i in idxs)
                ev = q["evidence"]
                hits = len(ev & sel)
                tup = (hits / len(ev), 1.0 if hits > 0 else 0.0, 1.0 if hits == len(ev) else 0.0)
                all_rows.append(tup)
                by_task.setdefault(q["task"], []).append(tup)
        out[domain] = {
            "all": {
                "n": len(all_rows),
                "turn_recall": round(fmean(r[0] for r in all_rows), 4),
                "any_support": round(fmean(r[1] for r in all_rows), 4),
                "all_support": round(fmean(r[2] for r in all_rows), 4),
            },
            "tasks": {
                t: {
                    "n": len(rows),
                    "turn_recall": round(fmean(r[0] for r in rows), 4),
                    "any_support": round(fmean(r[1] for r in rows), 4),
                    "all_support": round(fmean(r[2] for r in rows), 4),
                }
                for t, rows in sorted(by_task.items())
            },
        }

    # Multi-benchmark equal-family composite (80% macro + 20% min-family)
    fam_scores = [
        out["locomo_8"]["all"]["all_support"],
        out["locomo_8"]["tasks"]["multi-hop"]["all_support"],
        out["locomo_8"]["tasks"]["temporal"]["all_support"],
        out["personamem_55"]["all"]["any_support"],
        out["qmsum_val"]["all"]["turn_recall"],
    ]
    macro = fmean(fam_scores)
    worst = min(fam_scores)
    p95_ms = float(np.percentile(latencies_ms, 95))
    lat_pen = max(0.0, (p95_ms - 45.0) * 0.002)
    fitness = 0.80 * macro + 0.20 * worst - lat_pen
    return {
        "budget": budget,
        "fitness": round(fitness, 5),
        "macro_5": round(macro, 5),
        "worst_5": round(worst, 5),
        "p95_ms": round(p95_ms, 3),
        "elapsed_s": round(perf_counter() - t0, 2),
        "domains": out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="gemma2")
    parser.add_argument("--force-cache", action="store_true")
    args = parser.parse_args()
    bundle = build_or_load_cache(args.encoder, force=args.force_cache)
    for budget in (2048, 4096):
        base = evaluate_policy(bundle, policy_baseline_greedy, budget=budget)
        v2 = evaluate_policy(bundle, policy_seed_v2, budget=budget)
        print(f"\n=== Encoder={args.encoder} Budget={budget}B ===")
        print(
            f"  Baseline: fit={base['fitness']:.4f} | L8-all={base['domains']['locomo_8']['all']['all_support'] * 100:.2f}% "
            f"| L8-MH={base['domains']['locomo_8']['tasks']['multi-hop']['all_support'] * 100:.2f}% "
            f"| L8-Temp={base['domains']['locomo_8']['tasks']['temporal']['all_support'] * 100:.2f}% "
            f"| PM-any={base['domains']['personamem_55']['all']['any_support'] * 100:.2f}% "
            f"| QM-rec={base['domains']['qmsum_val']['all']['turn_recall'] * 100:.2f}% "
            f"| p95={base['p95_ms']:.2f}ms"
        )
        print(
            f"  Seed v2 : fit={v2['fitness']:.4f} | L8-all={v2['domains']['locomo_8']['all']['all_support'] * 100:.2f}% "
            f"| L8-MH={v2['domains']['locomo_8']['tasks']['multi-hop']['all_support'] * 100:.2f}% "
            f"| L8-Temp={v2['domains']['locomo_8']['tasks']['temporal']['all_support'] * 100:.2f}% "
            f"| PM-any={v2['domains']['personamem_55']['all']['any_support'] * 100:.2f}% "
            f"| QM-rec={v2['domains']['qmsum_val']['all']['turn_recall'] * 100:.2f}% "
            f"| p95={v2['p95_ms']:.2f}ms"
        )
        out_path = CACHE_DIR / f"stage1_seed_compare_{args.encoder}_{budget}.json"
        out_path.write_text(
            json.dumps({"baseline": base, "seed_v2": v2}, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
