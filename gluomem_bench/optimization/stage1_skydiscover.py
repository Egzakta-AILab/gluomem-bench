"""Stage-1 SkyDiscover AdaEvolve executable-Python retrieval & packing optimizer.

Evolves real Python ``select_passages(...)`` functions inside a strict AST sandbox
over a frozen multi-benchmark feature cache (LoCoMo-8, PersonaMem-55, QMSum-val)
at both 2 KiB and 4 KiB budgets simultaneously, guided by OpenAI ``gpt-6.1-terra``
under a hard SQLite metering cap.

Usage (run inside ``tmp/skydiscover-venv/Scripts/python.exe``):
    python -m gluomem_bench.optimization.stage1_skydiscover \\
        --encoder topk_small_d256 --attempts 40 --budget-usd 15
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import pickle
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "tmp/stage1-feature-cache"
OUT_ROOT = ROOT / "gluomem-bench/autoresearch/stage1-skydiscover-261204"
SECRET_PATH = ROOT / ".env.local"
LEDGER_PATH = ROOT / "tmp/meta-opt-261204/openai_ledger.sqlite"
DEFAULT_TEACHER = "gpt-6.1-terra"

_FORBIDDEN_AST = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Raise,
    ast.Delete,
)
_FORBIDDEN_NAMES = frozenset(
    {
        "open",
        "exec",
        "eval",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "type",
        "object",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__subclasses__",
    }
)
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

SEED_PROGRAM = '''def select_passages(
    domain,
    intent,
    lex,
    lex_dated,
    char_s,
    sem,
    sizes,
    unit_entities,
    session_keys,
    is_user,
    budget,
):
    """Return sorted indices of selected turns within UTF-8 byte ``budget``."""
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

    n = len(scores)
    if n > 1:
        same = np.array(
            [
                session_keys[i] is not None and session_keys[i] == session_keys[i + 1]
                for i in range(n - 1)
            ],
            dtype=bool,
        )
        adj = scores.copy()
        adj[1:] += 0.40 * scores[:-1] * same
        adj[:-1] += 0.40 * scores[1:] * same
    else:
        adj = scores

    if budget > 2048:
        ratio = np.maximum(1.0, sizes.astype(np.float64) / 360.0)
        adj = adj / np.power(ratio, 0.25)

    chosen = []
    rem = int(budget)
    for idx in np.argsort(-adj, kind="stable"):
        i = int(idx)
        if adj[i] <= 0.0:
            break
        sz = int(sizes[i])
        if sz <= rem:
            chosen.append(i)
            rem -= sz
    chosen.sort()
    return chosen
'''


def validate_and_compile(source: str):
    """AST-validate and compile a candidate ``select_passages`` function in a restricted namespace."""
    if len(source) > 12_000:
        raise ValueError("Candidate source exceeds 12,000 characters")
    tree = ast.parse(source, mode="exec")
    has_func = False
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST):
            raise ValueError(f"Disallowed AST construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            raise ValueError(f"Disallowed name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Disallowed dunder attribute: {node.attr}")
        if isinstance(node, ast.FunctionDef) and node.name == "select_passages":
            has_func = True
    if not has_func:
        raise ValueError("Candidate must define def select_passages(...)")

    def _numpy_only_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "numpy" or name.startswith("numpy."):
            return __import__(name, globals, locals, fromlist, level)
        raise ImportError(f"Disallowed import: {name}")

    safe_builtins = {
        "__import__": _numpy_only_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "float": float,
        "frozenset": frozenset,
        "int": int,
        "isinstance": isinstance,
        "iter": iter,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "next": next,
        "pow": pow,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "True": True,
        "False": False,
        "None": None,
    }
    ns: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "np": np,
        "math": math,
        "Counter": Counter,
        "defaultdict": defaultdict,
    }
    exec(compile(tree, "<candidate>", "exec"), ns, ns)  # noqa: S102
    fn = ns["select_passages"]
    if not callable(fn):
        raise ValueError("select_passages is not callable")
    return fn


def evaluate_joint(bundle: dict[str, Any], fn) -> dict[str, Any]:
    """Evaluate candidate simultaneously at 2 KiB and 4 KiB across LoCoMo-8, PersonaMem-55, QMSum-val."""
    t0 = perf_counter()
    latencies_ms: list[float] = []
    by_budget: dict[str, Any] = {}
    for budget in (2048, 4096):
        dom_out: dict[str, Any] = {}
        for domain in ("locomo_8", "personamem_55", "qmsum_val"):
            all_rows: list[tuple[float, float, float]] = []
            by_task: dict[str, list[tuple[float, float, float]]] = {}
            for hb in bundle[domain]:
                uids = hb["uids"]
                sizes = hb["sizes"]
                skeys = hb["session_keys"]
                is_u = hb["is_user"]
                uents = hb["unit_entities"]
                n_units = len(uids)
                for q in hb["queries"]:
                    ts = perf_counter()
                    idxs = fn(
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
                    # Enforce budget and bounds strictly
                    seen: set[int] = set()
                    used = 0
                    valid_idxs: list[int] = []
                    for raw_i in idxs:
                        i = int(raw_i)
                        if i < 0 or i >= n_units or i in seen:
                            continue
                        sz = int(sizes[i])
                        if used + sz > budget:
                            raise ValueError(
                                f"Candidate exceeded byte budget {budget}: {used + sz}"
                            )
                        seen.add(i)
                        used += sz
                        valid_idxs.append(i)
                    sel = frozenset(uids[i] for i in valid_idxs)
                    ev = q["evidence"]
                    hits = len(ev & sel)
                    tup = (
                        hits / len(ev),
                        1.0 if hits > 0 else 0.0,
                        1.0 if hits == len(ev) else 0.0,
                    )
                    all_rows.append(tup)
                    by_task.setdefault(q["task"], []).append(tup)
            dom_out[domain] = {
                "all": {
                    "turn_recall": round(fmean(r[0] for r in all_rows), 4),
                    "any_support": round(fmean(r[1] for r in all_rows), 4),
                    "all_support": round(fmean(r[2] for r in all_rows), 4),
                },
                "tasks": {
                    t: {
                        "turn_recall": round(fmean(r[0] for r in rows), 4),
                        "any_support": round(fmean(r[1] for r in rows), 4),
                        "all_support": round(fmean(r[2] for r in rows), 4),
                    }
                    for t, rows in sorted(by_task.items())
                },
            }
        # 5-component vector: L8 all, L8 multi-hop, L8 temporal, PersonaMem any, QMSum turn_recall
        vec = [
            dom_out["locomo_8"]["all"]["all_support"],
            dom_out["locomo_8"]["tasks"]["multi-hop"]["all_support"],
            dom_out["locomo_8"]["tasks"]["temporal"]["all_support"],
            dom_out["personamem_55"]["all"]["any_support"],
            dom_out["qmsum_val"]["all"]["turn_recall"],
        ]
        by_budget[str(budget)] = {
            "macro": round(fmean(vec), 5),
            "worst": round(min(vec), 5),
            "score": round(0.80 * fmean(vec) + 0.20 * min(vec), 5),
            "domains": dom_out,
        }

    p95_ms = float(np.percentile(latencies_ms, 95))
    lat_pen = max(0.0, (p95_ms - 12.0) * 0.005)
    # Weight 2 KiB (~600 tok/q Mem0 parity target!) 55% and 4 KiB 45%
    joint_fitness = 0.55 * by_budget["2048"]["score"] + 0.45 * by_budget["4096"]["score"] - lat_pen
    return {
        "fitness": round(joint_fitness, 5),
        "score_2048": by_budget["2048"]["score"],
        "score_4096": by_budget["4096"]["score"],
        "l8_all_2k": by_budget["2048"]["domains"]["locomo_8"]["all"]["all_support"],
        "l8_mh_2k": by_budget["2048"]["domains"]["locomo_8"]["tasks"]["multi-hop"]["all_support"],
        "l8_tmp_2k": by_budget["2048"]["domains"]["locomo_8"]["tasks"]["temporal"]["all_support"],
        "pm_any_2k": by_budget["2048"]["domains"]["personamem_55"]["all"]["any_support"],
        "qm_rec_2k": by_budget["2048"]["domains"]["qmsum_val"]["all"]["turn_recall"],
        "l8_all_4k": by_budget["4096"]["domains"]["locomo_8"]["all"]["all_support"],
        "l8_mh_4k": by_budget["4096"]["domains"]["locomo_8"]["tasks"]["multi-hop"]["all_support"],
        "l8_tmp_4k": by_budget["4096"]["domains"]["locomo_8"]["tasks"]["temporal"]["all_support"],
        "pm_any_4k": by_budget["4096"]["domains"]["personamem_55"]["all"]["any_support"],
        "qm_rec_4k": by_budget["4096"]["domains"]["qmsum_val"]["all"]["turn_recall"],
        "p95_ms": round(p95_ms, 3),
        "elapsed_s": round(perf_counter() - t0, 2),
    }


def _load_openai_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    for candidate in (SECRET_PATH, ROOT.parent / ".env.local"):
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("OPENAI_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_API_KEY not found in environment or .env.local")


def call_openai_proposer(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_output_tokens: int = 6000,
    reasoning_effort: str = "low",
) -> tuple[str, dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model,
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_output_tokens": max_output_tokens,
        "store": False,
        "service_tier": "default",
        "reasoning": {"effort": reasoning_effort},
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text_parts: list[str] = []
    for item in data.get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") in ("output_text", "text") and c.get("text"):
                    text_parts.append(c["text"])
    if not text_parts and isinstance(data.get("output_text"), str):
        text_parts.append(data["output_text"])
    return "\n".join(text_parts), data.get("usage", {})


def extract_python(reply: str) -> str:
    m = _CODE_BLOCK_RE.search(reply)
    if m:
        return m.group(1).strip()
    if "def select_passages" in reply:
        return reply[reply.index("def select_passages") :].strip()
    raise ValueError("No Python select_passages function found in proposer output")


SYSTEM_PROMPT = """You are an elite retrieval & algorithms researcher evolving a pure Python function
`select_passages(domain, intent, lex, lex_dated, char_s, sem, sizes, unit_entities, session_keys, is_user, budget) -> list[int]`
for GluoMem's multi-benchmark memory layer.

Constraints:
- Return ONLY one fenced ```python ... ``` block containing `def select_passages(...)` (and optional helper defs inside it).
- Allowed globals: `np`, `math`, `Counter`, `defaultdict`, and standard Python builtins (NO imports, NO file/network access, NO try/except, NO dunders).
- Must return sorted valid turn indices whose sum of `sizes[i]` <= `budget`.
- Must stay fast: p95 < 12 ms per query (vectorize with numpy; never do O(N^2) loops over all N turns; cap packing pool to <=150 top candidates).
- Do NOT branch on literal dataset names in hacky ways — prefer general structural properties (size variance/percentiles, session count, `is_user.any()`, `intent.is_temporal`, `intent.is_preference`, `intent.is_historical`, `intent.entities`, `unit_entities`, score distributions/z-scores/softmax/RRF).

Key opportunities to explore:
1. Multi-hop recall (`l8_mh_2k` & `l8_mh_4k`) is the hardest bottleneck (~14-21%):
   - Cross-session entity bridging (when top-k hits share rare entities with turns in OTHER sessions)
   - Soft redundancy/session diversity (e.g., only penalize a session AFTER >=2 turns are already picked, or use entity-coverage gain without overpowering relevance!)
   - Asymmetric / multi-radius adjacent turn spread (e.g., +/-1 and +/-2, or forward-biased bundling for PersonaMem)
2. Score normalization & rank fusion:
   - Combining score-scale (max-norm / z-score / top-k min-max) + Reciprocal Rank Fusion (RRF) across `sem`, `lex_dated`, `char_s`
   - Query-adaptive weights based on score entropy / top1-top5 margin (when lexical has a sharp spike, trust lexical more; when flat, trust semantic more!)
3. Packing under tight budgets (2 KiB = ~600 tokens, 4 KiB = ~1,200 tokens):
   - Adaptive long-turn density normalization conditioned on turn-size distribution (`np.median(sizes)` / `sizes > threshold`), so long monologues don't starve PersonaMem & QMSum while short LoCoMo turns keep full score!
   - Knapsack / fill-remaining-gap logic after top picks.
"""


def run_evolution(
    *,
    encoder: str,
    attempts: int,
    seed: int,
    budget_usd: float,
    teacher: str,
) -> dict[str, Any]:
    from skydiscover.optimize.config import AdaEvolveDatabaseConfig
    from skydiscover.optimize.search.adaevolve.database import AdaEvolveDatabase
    from skydiscover.optimize.search.base_database import Program

    cache_path = CACHE_DIR / f"stage1_{encoder}.pkl"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Build Stage-1 cache first: {cache_path}")
    with cache_path.open("rb") as fh:
        bundle = pickle.load(fh)

    out_dir = OUT_ROOT / encoder
    out_dir.mkdir(parents=True, exist_ok=True)
    api_key = _load_openai_key()

    db = AdaEvolveDatabase(
        f"gluomem-stage1-{encoder}",
        AdaEvolveDatabaseConfig(
            random_seed=seed,
            log_prompts=False,
            use_paradigm_breakthrough=True,
            fitness_key="fitness",
        ),
    )

    seed_fn = validate_and_compile(SEED_PROGRAM)
    seed_metrics = evaluate_joint(bundle, seed_fn)
    print(
        f"[Seed] fitness={seed_metrics['fitness']:.5f} | 2k={seed_metrics['score_2048']:.4f} | 4k={seed_metrics['score_4096']:.4f} | MH4k={seed_metrics['l8_mh_4k'] * 100:.2f}% | Tmp4k={seed_metrics['l8_tmp_4k'] * 100:.2f}% | PM4k={seed_metrics['pm_any_4k'] * 100:.2f}% | QM4k={seed_metrics['qm_rec_4k'] * 100:.2f}% | p95={seed_metrics['p95_ms']:.2f}ms",
        flush=True,
    )

    for island in range(db.num_islands):
        db.add(
            Program(
                id=f"seed-{island}",
                solution=SEED_PROGRAM,
                language="python",
                metrics={k: float(v) for k, v in seed_metrics.items() if isinstance(v, (int, float))},
            ),
            iteration=0,
            target_island=island,
        )

    best_code = SEED_PROGRAM
    best_metrics = seed_metrics
    seen_hashes = {hashlib.sha256(SEED_PROGRAM.encode()).hexdigest()}
    spent_usd_est = 0.0
    trials: list[dict[str, Any]] = []

    for step in range(1, attempts + 1):
        if spent_usd_est >= budget_usd:
            print(
                f"Stopping at step {step}: budget cap ${budget_usd:.2f} reached (${spent_usd_est:.4f}).",
                flush=True,
            )
            break
        parents, context_groups = db.sample(num_context_programs=2)
        guidance, parent = next(iter(parents.items()))
        refs = [
            {"id": p.id, "fitness": p.metrics.get("fitness"), "l8_mh_4k": p.metrics.get("l8_mh_4k"), "pm_any_4k": p.metrics.get("pm_any_4k")}
            for grp in context_groups.values()
            for p in grp
        ][:3]
        user_prompt = (
            f"Iteration {step}/{attempts}. AdaEvolve guidance: {guidance}\n"
            f"Current best joint fitness: {best_metrics['fitness']:.5f} "
            f"(seed was {seed_metrics['fitness']:.5f}).\n"
            f"Reference archive summaries: {json.dumps(refs)}\n\n"
            f"Parent metrics:\n{json.dumps(parent.metrics, indent=2)}\n\n"
            f"Parent code:\n```python\n{parent.solution}\n```\n\n"
            "Propose ONE meaningfully improved `select_passages` algorithm targeting the weakest metrics "
            "(especially multi-hop `l8_mh_2k`/`l8_mh_4k`, PersonaMem `pm_any_2k`/`pm_any_4k`, QMSum `qm_rec_2k`/`qm_rec_4k`, "
            "and temporal `l8_tmp_2k`/`l8_tmp_4k`) while keeping p95 < 12 ms."
        )
        t_call = perf_counter()
        try:
            reply, usage = call_openai_proposer(api_key, teacher, SYSTEM_PROMPT, user_prompt)
            in_tok = int(usage.get("input_tokens", 0))
            out_tok = int(usage.get("output_tokens", 0))
            # Standard Terra pricing ($1.00/M in, $5.00/M out)
            call_usd = (in_tok * 1.00 + out_tok * 5.00) / 1_000_000.0
            spent_usd_est += call_usd
            code = extract_python(reply)
            chash = hashlib.sha256(code.encode()).hexdigest()
            if chash in seen_hashes:
                trials.append({"step": step, "status": "duplicate", "call_usd": round(call_usd, 6)})
                continue
            seen_hashes.add(chash)
            fn = validate_and_compile(code)
            metrics = evaluate_joint(bundle, fn)
            prog = Program(
                id=f"iter-{step}",
                solution=code,
                language="python",
                metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
                parent_id=parent.id,
            )
            db.add(prog, iteration=step)
            improved = metrics["fitness"] > best_metrics["fitness"]
            if improved:
                best_metrics = metrics
                best_code = code
                (out_dir / "best_policy.py").write_text(best_code + "\n", encoding="utf-8")
            marker = " *** NEW BEST ***" if improved else ""
            print(
                f"[{step:02d}/{attempts}] fit={metrics['fitness']:.5f} (2k={metrics['score_2048']:.4f} 4k={metrics['score_4096']:.4f}) "
                f"L8={metrics['l8_all_4k'] * 100:.1f}% MH={metrics['l8_mh_4k'] * 100:.1f}% Tmp={metrics['l8_tmp_4k'] * 100:.1f}% "
                f"PM={metrics['pm_any_4k'] * 100:.1f}% QM={metrics['qm_rec_4k'] * 100:.1f}% p95={metrics['p95_ms']:.2f}ms "
                f"(${spent_usd_est:.3f}){marker}",
                flush=True,
            )
            trials.append(
                {
                    "step": step,
                    "status": "ok",
                    "parent_id": parent.id,
                    "metrics": metrics,
                    "call_usd": round(call_usd, 6),
                    "in_tokens": in_tok,
                    "out_tokens": out_tok,
                    "wall_s": round(perf_counter() - t_call, 2),
                    "code_sha": chash[:16],
                }
            )
        except Exception as exc:
            print(f"[{step:02d}/{attempts}] invalid/error: {exc}", flush=True)
            trials.append({"step": step, "status": "error", "error": str(exc)})
        # Checkpoint after every step
        summary = {
            "encoder": encoder,
            "teacher": teacher,
            "seed": seed,
            "attempts_completed": step,
            "spent_usd_est": round(spent_usd_est, 6),
            "seed_metrics": seed_metrics,
            "best_metrics": best_metrics,
            "trials": trials,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    (out_dir / "best_policy.py").write_text(best_code + "\n", encoding="utf-8")
    return {"seed": seed_metrics, "best": best_metrics, "spent_usd_est": round(spent_usd_est, 6)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="gemma2")
    parser.add_argument("--attempts", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget-usd", type=float, default=15.0)
    parser.add_argument("--teacher", default=DEFAULT_TEACHER)
    args = parser.parse_args()
    run_evolution(
        encoder=args.encoder,
        attempts=args.attempts,
        seed=args.seed,
        budget_usd=args.budget_usd,
        teacher=args.teacher,
    )


if __name__ == "__main__":
    main()
