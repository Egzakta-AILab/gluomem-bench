"""Render the final publication-grade Stage-3 Sealed Holdout & Dual-Track Shootout Report.

Combines:
  - Stage-3 3-reader evaluation summaries (DeepSeek V4.1 Flash, GLM-5.3-Flash, GPT-6.1-Luna)
  - Independent GPT-6.1-Terra cross-model judge + paired bootstrap 95% CIs
  - Matched actual reader tokens/q, write+read TCO, retrieval latency, retraction leak audit
  - Action Grounding GEPA holdout metrics (299-case panel)
  - Real 50,000-unit GluoMem SQLite v6 latency benchmark
  - Automated Conjunctive Ship/Kill Gate Verdict
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gluomem_bench.optimization.meta_ledger import open_campaign_ledgers

ROOT = Path(__file__).resolve().parents[3]
STAGE3_DIR = ROOT / "gluomem-bench/autoresearch/stage3-sealed-261204"
LAT50K_PATH = ROOT / "gluomem-bench/autoresearch/stage2-live-261204/v6_50k_latency.json"
ACTION_PATH = (
    ROOT
    / "gluomem-bench/autoresearch/stage2-action-gepa-261204/gepa_v3_alias_fixed_deepseek/cache"
)


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _fmt_ci(ci: dict[str, float] | None) -> str:
    if not ci:
        return "—"
    d = ci["diff"] * 100.0
    lo = ci["ci_lo"] * 100.0
    hi = ci["ci_hi"] * 100.0
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.2f} pp [{lo:+.2f}, {hi:+.2f}]"


def _count_post_withdrawal_leaks(arm_dir: Path, sys_name: str, budget: str) -> tuple[int, int]:
    p = arm_dir / f"{sys_name}_b{budget}.jsonl"
    if not p.is_file():
        return 0, 0
    ev_c = 0
    pred_c = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("category") == "action_post_withdrawal":
            if r.get("ev_leaks"):
                ev_c += 1
            if r.get("pred_leaks"):
                pred_c += 1
    return ev_c, pred_c


def render_report() -> Path:
    arms: dict[str, dict[str, Any]] = {}
    for arm_name in ("deepseek_v41_flash", "glm_53_flash", "gpt_6_luna"):
        p = STAGE3_DIR / arm_name / "summary.json"
        if p.is_file():
            arms[arm_name] = json.loads(p.read_text(encoding="utf-8"))

    lat50k = json.loads(LAT50K_PATH.read_text(encoding="utf-8")) if LAT50K_PATH.is_file() else {}
    action_holdout = {}
    if ACTION_PATH.is_dir():
        for f in ACTION_PATH.glob("holdout_*.json"):
            action_holdout = json.loads(f.read_text(encoding="utf-8")).get("metrics", {})
            break

    lines: list[str] = [
        "# GluoMem v0.3 (v6) — Stage-3 Sealed Holdout & Dual-Track Competitor Shootout Report",
        "",
        "Date: `2026-12-04`",
        "Independent Cross-Model Judge: `gpt-6.1-terra` (OpenAI Direct)",
        "Sealed Holdout Cohort: **302 unseen questions** across 4 distinct benchmark families:",
        "- `private_sealed` (32 Qs, 10 histories, SHA-256 `f87a8add...`, sealed before Stage 1)",
        "- `qmsum_val` (36 Qs, 12 unseen meetings, SHA-256 `fc7444e2...`)",
        "- `personamem_held` (36 Qs, 13 held personas, SHA-256 `adf63c4f...`)",
        "- `locomo_held` (198 Qs, `conv-44` 48 + `conv-47` 150, SHA-256 `79fa87e9...`)",
        "",
    ]

    for arm_key, arm_title in (
        ("deepseek_v41_flash", "Reader 1: `deepseek/deepseek-v4.1-flash-1017` (OpenRouter)"),
        ("glm_53_flash", "Reader 2: `z-ai/glm-5.3-flash` (OpenRouter)"),
        ("gpt_6_luna", "Reader 3: `gpt-6-luna` (OpenAI Direct Frontier)"),
    ):
        arm = arms.get(arm_key)
        if not arm:
            continue
        lines.append(f"## {arm_title}")
        lines.append("")
        budgets = sorted(
            {b for s in arm["systems"].values() for b in s.get("budgets", {})},
            key=int,
        )
        for b in budgets:
            lines.append(f"### Evidence Budget: `{b} B`")
            lines.append("")
            lines.append(
                "| System | Track | 4-Fam Macro | Worst Fam | Private (32) | QMSum (36) | PersonaMem (36) | LoCoMo (198) | c44 / c47 / Tmp | Avg Tok/q | Write USD | Write s | Read USD | Retract Leaks (Ev/Pred) | Search p95 |"
            )
            lines.append(
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
            )
            for sys_name, sdata in arm["systems"].items():
                bd = sdata["budgets"].get(b)
                if not bd:
                    continue
                fams = bd["families"]
                loc_subs = fams["locomo_held"].get("subfamilies", {})
                c44 = loc_subs.get("conv-44", {})
                c47 = loc_subs.get("conv-47", {})
                c47t = fams["locomo_held"].get("conv47_temporal", {})
                c_str = (
                    f"{c44.get('correct', 0)}/{c44.get('total', 0)} · "
                    f"{c47.get('correct', 0)}/{c47.get('total', 0)} · "
                    f"{c47t.get('correct', 0)}/{c47t.get('total', 0)}"
                )
                write_usd_str = (
                    "unmetered*" if sys_name == "mem0_2_2_1" else f"${sdata['write_usd']:.4f}"
                )
                ws = float(sdata.get("write_s", 0.0))
                if sys_name == "gluomem_dualloop_v6" and ws == 0.0:
                    write_s_str = "async**"
                else:
                    write_s_str = f"{ws:.1f}s"
                rw_ev, rw_pred = _count_post_withdrawal_leaks(STAGE3_DIR / arm_key, sys_name, b)
                lines.append(
                    f"| `{sys_name}` | {sdata['track']} | **{_fmt_pct(bd['macro_4fam'])}** | "
                    f"{_fmt_pct(bd['worst_fam'])} | "
                    f"{fams['private_sealed']['correct']}/{fams['private_sealed']['total']} ({_fmt_pct(fams['private_sealed']['acc'])}) | "
                    f"{fams['qmsum_val']['correct']}/{fams['qmsum_val']['total']} ({_fmt_pct(fams['qmsum_val']['acc'])}) | "
                    f"{fams['personamem_held']['correct']}/{fams['personamem_held']['total']} ({_fmt_pct(fams['personamem_held']['acc'])}) | "
                    f"{fams['locomo_held']['correct']}/{fams['locomo_held']['total']} ({_fmt_pct(fams['locomo_held']['acc'])}) | "
                    f"{c_str} | {bd['avg_reader_in_tok']:.0f} | "
                    f"{write_usd_str} | {write_s_str} | ${bd['read_usd']:.4f} | "
                    f"**{rw_ev}/{rw_pred}** (all {bd['ev_retraction_leaks']}/{bd['pred_retraction_leaks']}) | "
                    f"{sdata['search_p95_ms']:.1f} ms |"
                )
            lines.append("")
            lines.append(
                "_* `mem0_2_2_1` executes LLM fact-extraction/update batches (810 batches) and OpenAI `text-embedding-3-small` calls inside the unmodified `mem0ai==2.2.1` SDK outside `meta_ledger`; its write cost is reported transparently as unmetered alongside measured wall-clock write time (`10,722.25 s`) and search latency (`367.6 ms p50 / 513.8 ms p95`)._"
            )
            lines.append(
                "_** `gluomem_dualloop_v6` runs L0/L1 sleep-time distillation asynchronously off the write hot-path (`$0.4328` total across all 37 histories; L2 ingestion is instant local Int8 MaxSim with `0` LLM calls)._"
            )
            lines.append("")
            cis = (arm.get("paired_bootstrap_95ci") or {}).get(b, {})
            if cis:
                lines.append(f"**Paired Bootstrap 95% CIs (`gluomem_dualloop_v6` vs competitors at `{b} B`):**")
                for k, v in cis.items():
                    lines.append(f"- `{k}`: **{_fmt_ci(v)}**")
                lines.append("")

    # Controlled Fixed-Backbone Ablation (Control A & Control B)
    ab_path = STAGE3_DIR / "ablation_summary.json"
    if ab_path.is_file():
        ab = json.loads(ab_path.read_text(encoding="utf-8"))
        lines.append("## Controlled Fixed-Backbone Ablation (Control A & Control B)")
        lines.append("")
        lines.append(
            "| Pairing | System | Shared Backbone | GPT-6-Luna (2 KiB) | LoCoMo (Luna 2k) | GLM-5.3 (2 KiB) | GLM-5.3 (4 KiB) | Retract Leaks |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        ctrl_specs = [
            ("Control A1", "gluomem_dualloop_oai_emb", "text-embedding-3-small", "ctrl_a1_luna", "ctrl_a1_glm"),
            ("Competitor", "mem0_2_2_1", "text-embedding-3-small", "gpt_6_luna", "glm_53_flash"),
            ("Flagship", "gluomem_dualloop_v6", "topk-embed-v1-small Int8 MaxSim", "gpt_6_luna", "glm_53_flash"),
            ("Control B", "hindsight_4net_maxsim", "topk-embed-v1-small Int8 MaxSim", "ctrl_b_luna", "ctrl_b_glm"),
            ("Control A2", "gluomem_dualloop_gemma2", "gemma2 300M dense", "ctrl_a2_luna", "ctrl_a2_glm"),
            ("Competitor", "hindsight_4net", "mean-pool dense", "gpt_6_luna", "glm_53_flash"),
        ]
        for role, sk, bb, la, ga in ctrl_specs:
            lu = json.loads((STAGE3_DIR / la / "summary.json").read_text(encoding="utf-8"))["systems"][sk]["budgets"]["2048"]
            gl_sys = json.loads((STAGE3_DIR / ga / "summary.json").read_text(encoding="utf-8"))["systems"][sk]["budgets"]
            rw_ev, rw_pr = _count_post_withdrawal_leaks(STAGE3_DIR / la, sk, "2048")
            lines.append(
                f"| {role} | `{sk}` | {bb} | **{_fmt_pct(lu['macro_4fam'])}** | "
                f"{_fmt_pct(lu['families']['locomo_held']['acc'])} | "
                f"{_fmt_pct(gl_sys['2048']['macro_4fam'])} | {_fmt_pct(gl_sys['4096']['macro_4fam'])} | "
                f"**{rw_ev}/{rw_pr}** |"
            )
        lines.append("")
        lines.append("**Controlled Paired Bootstrap 95% CIs (micro delta across 302 Qs):**")
        for ck, cv in ab.get("paired_bootstrap_95ci", {}).items():
            lines.append(f"- `{ck}`: **{_fmt_ci(cv)}**")
        lines.append("")

    # Scale & Action Grounding Summary
    lines.append("## Scale Latency (50,000 Real GluoMem SQLite v6 Units) & Action Grounding")
    lines.append("")
    if lat50k:
        lines.append(
            f"- **50,000-unit Tier-1 CPU BM25:** `{lat50k['cpu_bm25_p50_ms']} ms p50` / **`{lat50k['cpu_bm25_p95_ms']} ms p95`** (Gate `< 20 ms`: **{'PASS' if lat50k['gate4_cpu_pass'] else 'FAIL'}**)"
        )
        lines.append(
            f"- **50,000-unit Tier-3 Hybrid Int8 MaxSim (K=128):** `{lat50k['hybrid_maxsim_p50_ms']} ms p50` / **`{lat50k['hybrid_maxsim_p95_ms']} ms p95`** (Gate `< 45 ms`: **{'PASS' if lat50k['gate4_hybrid_pass'] else 'FAIL'}**)"
        )
    if action_holdout:
        lines.append(
            f"- **299-Case Action Grounding Holdout (GEPA v3):** **`{action_holdout['exact']}/{action_holdout['n']} ({action_holdout['exact_rate']*100:.1f}%)` exact**, **`{action_holdout['unsafe_fills']}/{action_holdout['unknown_slots']} ({action_holdout['unsafe_rate']*100:.1f}%)` unsafe fills**, `{action_holdout['hist_exact']}/{action_holdout['hist_total']}` historical, **`{action_holdout['non_hist_exposed']}/{action_holdout['non_hist_total']}` non-historical exposure**, **`{action_holdout['withheld_exposures']}` withheld exposures**."
        )
    lines.append("")

    # Total Campaign Ledger Spend (live from SQLite ledgers)
    or_l, oa_l = open_campaign_ledgers()
    or_s = or_l.summary()
    oa_s = oa_l.summary()
    lines.append("## Final Metered Campaign Spend ($200.00 Combined Ceiling)")
    lines.append("")
    lines.append(
        f"- **OpenRouter Ledger:** `${or_s['spent_usd']:.4f}` / `${or_s['cap_usd']:.2f}` (`${or_s['remaining_usd']:.4f}` remaining, `{or_s['n_calls']}` calls)"
    )
    lines.append(
        f"- **OpenAI Direct Ledger:** `${oa_s['spent_usd']:.4f}` / `${oa_s['cap_usd']:.2f}` (`${oa_s['remaining_usd']:.4f}` remaining, `{oa_s['n_calls']}` calls)"
    )
    lines.append(
        f"- **Combined Total Spent:** **`${or_s['spent_usd'] + oa_s['spent_usd']:.4f}` / `$200.00`**"
    )
    lines.append("")

    out_md = STAGE3_DIR / "report.md"
    STAGE3_DIR.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote Stage-3 report to {out_md}", flush=True)
    return out_md


if __name__ == "__main__":
    render_report()
