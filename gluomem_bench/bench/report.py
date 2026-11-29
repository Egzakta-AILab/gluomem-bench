"""gluomem_bench.bench.report — family-separated report rendering + the CI gate.

"Reports never co-locate F1 with LLM-judge accuracy" is enforced in code:
every table is built from exactly one (metric_family, judge_family,
backbone) group and an internal check raises if a mixed group ever reaches
a table. Literature numbers (Mem0, the sibling hive-mind harness) appear
only in a prose citation block with their protocols spelled out — never as
table rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from gluomem_bench.bench.types import UNREGISTERED

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from gluomem_bench.bench.types import Prediction
    from gluomem_bench.config import BenchmarkCiGateConfig

# Different-protocol anchors: cited, tagged, never co-tabulated.
_CITATIONS = """\
## Different-protocol citations (NOT comparable rows)

Numbers below were produced under other harnesses/protocols; they are
context, not columns:

- Mem0 paper (arXiv:2504.19413): LoCoMo J=66.88 (Mem0) / 68.44 (Mem0-graph)
  — single GPT-4o-mini judge, ~1,540 questions, generous-grading rubric.
- hive-mind (sibling TS harness): LoCoMo trio-strict 67.8% / self-judge
  73.1% (+5.3pp inflation) — N=320 stratified seed 42, Opus 4.7 subject.
- LoCoMo full-context reference (literature): ~72.9% — beats memory systems
  at this scale; the RQ1 hypothesis is that this flips as history grows.
"""


def _group_key(entry: dict[str, Any]) -> tuple[str, str, str, str]:
    tag = entry["tag"]
    return (
        tag.get("protocol", UNREGISTERED),
        tag["metric_family"],
        tag["judge_family"],
        tag["backbone"],
    )


def _provenance_lines(manifest: dict[str, Any]) -> list[str]:
    """Protocol, scorer and model hashes; absent on pre-registry manifests."""
    lines: list[str] = []
    bench = manifest.get("benchmark")
    if bench:
        lines.append(
            f"- protocol: `{bench['protocol']}` (registry v{bench['registry_version']}, "
            f"entry digest `{bench['digest'][:16]}`, official={bench['official']})"
        )
        lines.append(f"- split: {bench['generalization']}")
        lines.append(f"- source ancestry: {', '.join(bench['source_ancestry'])}")
    judge = manifest["judge"]
    slugs = judge.get("model_slugs")
    if slugs:
        lines.append("- judge models: " + ", ".join(f"{b}=`{s}`" for b, s in sorted(slugs.items())))
    if "prompt_sha" in judge:
        lines.append(f"- judge prompt sha: `{judge['prompt_sha']}`")
    return lines


def _denominator_lines(denominators: dict[str, Any]) -> list[str]:
    preds = denominators["predictions"]
    judge = denominators["judge"]
    retrieval = denominators["retrieval"]

    def fmt(counts: dict[str, int]) -> str:
        return ", ".join(f"{k}={v}" for k, v in counts.items()) or "none"

    return [
        "## Denominators",
        "",
        f"- samples: {denominators['samples']} "
        f"(excluded from pool before sampling: {fmt(denominators['excluded_from_pool'])})",
        f"- answered: {preds['answered']}; abstained: {fmt(preds['abstained'])}; "
        f"failed: {fmt(preds['failed'])}",
        f"- judge records: {judge['records']}/{judge['expected_records']} "
        f"(missing: {fmt(judge['missing_by_backbone'])})",
        f"- retrieval scored: {retrieval['scored']} "
        f"(of which empty retrieval, scored zero: {retrieval['scored_with_empty_retrieval']}); "
        f"not applicable: {fmt(retrieval['not_applicable'])}",
        "",
    ]


def render_report(
    entries: Sequence[dict[str, Any]],
    manifest: dict[str, Any],
    denominators: dict[str, Any] | None = None,
) -> str:
    """Markdown report: one table per protocol group, citations as prose."""
    lines: list[str] = [
        f"# bench report — {manifest['run_id']}",
        "",
        f"- dataset: {manifest['dataset']} (sha `{manifest['dataset_sha']}`)",
        *_provenance_lines(manifest),
        f"- retriever: **{manifest['retriever']}**",
        (
            f"- answer: {manifest['answer']['model']} "
            f"(`{manifest['answer']['model_slug']}`, "
            f"backend={manifest['answer']['backend']})"
        ),
        (
            f"- judges: {', '.join(manifest['judge']['backbones'])} "
            f"(family={manifest['judge']['family']}, "
            f"backend={manifest['judge']['backend']})"
        ),
        f"- samples: {len(manifest['sample_ids'])} "
        f"(source={manifest['sample_source']}, seed={manifest['sample_seed']})",
        f"- created: {manifest['created_at']} @ git {manifest['git_sha']}",
        "",
    ]
    if denominators is not None:
        lines.extend(_denominator_lines(denominators))

    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for entry in entries:
        groups.setdefault(_group_key(entry), []).append(entry)

    for key, group in sorted(groups.items()):
        protocol, metric_family, judge_family, backbone = key
        # The acceptance invariant as code: a table renders exactly one
        # protocol group; anything else is a bug, not a formatting choice.
        mixed = {_group_key(e) for e in group}
        if mixed != {key}:
            raise AssertionError(f"mixed protocol groups in one table: {mixed}")
        judge_desc = (
            "objective (no LLM judge)" if judge_family == "none" else f"{judge_family} ({backbone})"
        )
        lines.append(f"## {metric_family} — {judge_desc} — `{protocol}`")
        lines.append("")
        lines.append("| scope | value | n |")
        lines.append("|---|---|---|")
        for entry in sorted(group, key=lambda e: e["scope"]):
            lines.append(f"| {entry['scope']} | {entry['value']:.4f} | {entry['n']} |")
        lines.append("")

    lines.append(_CITATIONS)
    return "\n".join(lines)


def check_gate(
    entries: Sequence[dict[str, Any]], gate: BenchmarkCiGateConfig
) -> tuple[bool, dict[str, Any]]:
    """Locate the gate metric's overall score; missing metric = config error,
    never a silent pass."""
    # qa_accuracy gates on the trio-strict headline; @k metrics are objective.
    wanted_judge = "trio_strict" if gate.metric == "qa_accuracy" else "none"
    for entry in entries:
        if (
            entry["scope"] == "overall"
            and entry["tag"]["metric_family"] == gate.metric
            and entry["tag"]["judge_family"] == wanted_judge
        ):
            return entry["value"] >= gate.min, entry
    raise ValueError(
        f"ci_gate metric '{gate.metric}' (judge_family={wanted_judge}) not "
        f"present in scores — the run never computed it"
    )


def _extract_ingest_cost(stats: Mapping[str, float] | None) -> tuple[float, float]:
    if not stats:
        return 0.0, 0.0
    if "ingest_tokens" in stats:
        ingest_tokens = float(stats["ingest_tokens"])
    elif "tokens" in stats:
        ingest_tokens = float(stats["tokens"])
    else:
        ingest_tokens = float(stats.get("prompt_tokens", 0.0)) + float(
            stats.get("completion_tokens", 0.0)
        )
    if "ingest_latency_ms" in stats:
        ingest_latency_ms = float(stats["ingest_latency_ms"])
    else:
        ingest_latency_ms = float(stats.get("latency_ms", 0.0))
    return ingest_tokens, ingest_latency_ms


def build_paired_comparison(
    system_predictions: Mapping[str, Sequence[Prediction]],
    system_scores: Mapping[str, Mapping[str, float]],
    *,
    total_samples: Sequence[str],
    ingest_stats: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Compare systems on both full coverage and their common scored intersection.

    Prevents denominator distortion (e.g. 107 vs 103 vs 71 completed samples)
    by reporting per-system coverage, unpaired mean, common-intersection paired
    mean, pairwise wins/losses/ties on the shared intersection, and full
    lifecycle token/latency costs (ingest + reader).
    """
    systems = sorted(set(system_predictions) | set(system_scores))
    total_order = list(dict.fromkeys(total_samples))
    total_set = set(total_order)
    total_n = len(total_order)

    common_sample_ids = (
        [sid for sid in total_order if all(sid in system_scores.get(s, {}) for s in systems)]
        if systems
        else []
    )
    common_n = len(common_sample_ids)

    per_system: dict[str, dict[str, Any]] = {}
    for sys_name in systems:
        scores_map = system_scores.get(sys_name, {})
        available_ids = [sid for sid in total_order if sid in scores_map]
        available_n = len(available_ids)
        unpaired_mean = (
            sum(float(scores_map[sid]) for sid in available_ids) / available_n
            if available_n
            else None
        )
        paired_mean = (
            sum(float(scores_map[sid]) for sid in common_sample_ids) / common_n
            if common_n
            else None
        )

        preds = [
            p
            for p in system_predictions.get(sys_name, ())
            if not total_set or p.sample_id in total_set
        ]
        reader_prompt_tokens = sum(int(p.prompt_tokens or 0) for p in preds)
        reader_completion_tokens = sum(int(p.completion_tokens or 0) for p in preds)
        reader_latency_ms = sum(float(p.latency_ms or 0.0) for p in preds)
        ingest_tokens, ingest_latency_ms = _extract_ingest_cost(
            ingest_stats.get(sys_name) if ingest_stats else None
        )
        total_tokens = ingest_tokens + reader_prompt_tokens + reader_completion_tokens
        total_latency_ms = ingest_latency_ms + reader_latency_ms

        per_system[sys_name] = {
            "total_n": total_n,
            "available_n": available_n,
            "missing_n": total_n - available_n,
            "coverage": available_n / total_n if total_n else 0.0,
            "unpaired_mean": unpaired_mean,
            "paired_mean": paired_mean,
            "paired_n": common_n,
            "lifecycle_cost": {
                "ingest_tokens": ingest_tokens,
                "reader_prompt_tokens": reader_prompt_tokens,
                "reader_completion_tokens": reader_completion_tokens,
                "total_tokens": total_tokens,
                "ingest_latency_ms": ingest_latency_ms,
                "reader_latency_ms": reader_latency_ms,
                "total_latency_ms": total_latency_ms,
            },
        }

    pairwise: dict[str, dict[str, Any]] = {}
    for i, sys_a in enumerate(systems):
        scores_a = system_scores.get(sys_a, {})
        for sys_b in systems[i + 1 :]:
            scores_b = system_scores.get(sys_b, {})
            wins = losses = ties = 0
            for sid in common_sample_ids:
                val_a = float(scores_a[sid])
                val_b = float(scores_b[sid])
                if val_a > val_b:
                    wins += 1
                elif val_a < val_b:
                    losses += 1
                else:
                    ties += 1
            mean_a = per_system[sys_a]["paired_mean"]
            mean_b = per_system[sys_b]["paired_mean"]
            pairwise[f"{sys_a}_vs_{sys_b}"] = {
                "system_a": sys_a,
                "system_b": sys_b,
                "paired_n": common_n,
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "mean_a": mean_a,
                "mean_b": mean_b,
                "delta": (mean_a - mean_b) if (mean_a is not None and mean_b is not None) else None,
            }

    return {
        "total_n": total_n,
        "common_n": common_n,
        "common_sample_ids": common_sample_ids,
        "systems": per_system,
        "pairwise": pairwise,
    }


__all__ = ["build_paired_comparison", "check_gate", "render_report"]
