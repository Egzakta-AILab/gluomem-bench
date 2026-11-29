"""gluomem_bench.bench.report — family-separated report rendering + the CI gate.

"Reports never co-locate F1 with LLM-judge accuracy" is enforced in code:
every table is built from exactly one (metric_family, judge_family,
backbone) group and an internal check raises if a mixed group ever reaches
a table. Literature numbers (Mem0, the sibling hive-mind harness) appear
only in a prose citation block with their protocols spelled out — never as
table rows.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gluomem_bench.bench.metrics import qa_scores_from_records
from gluomem_bench.bench.types import UNREGISTERED, JudgeRecord, Prediction, RetrievedDoc

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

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


def _load_run_dir_for_comparison(
    run_dir: Path,
) -> tuple[str, list[Prediction], dict[str, float], list[str], dict[str, float]]:
    """Load predictions, per-sample scores, sample IDs, and ingest stats from a run dir."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    manifest_path = run_dir / "manifest.json"
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    label = str(manifest.get("retriever") or manifest.get("system") or run_dir.name)
    sample_ids: list[str] = [str(sid) for sid in manifest.get("sample_ids", ())]

    predictions: list[Prediction] = []
    pred_scores: dict[str, float] = {}
    predictions_path = run_dir / "predictions.jsonl"
    if predictions_path.is_file():
        for line in predictions_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sid = str(row["sample_id"] if "sample_id" in row else row["sample"]["id"])
            retrieved_raw = row.get("retrieved") or ()
            retrieved = tuple(
                RetrievedDoc(**d) if isinstance(d, dict) else d for d in retrieved_raw
            )
            predictions.append(
                Prediction(
                    sample_id=sid,
                    answer=str(row.get("answer", "")),
                    retrieved=retrieved,
                    abstained=bool(row.get("abstained", False)),
                    prompt_tokens=row.get("prompt_tokens"),
                    completion_tokens=row.get("completion_tokens"),
                    latency_ms=row.get("latency_ms"),
                    abstention=row.get("abstention"),
                    failure=row.get("failure"),
                )
            )
            sample_ids.append(sid)
            if isinstance(row.get("score"), (int, float)) and not isinstance(
                row.get("score"), bool
            ):
                pred_scores[sid] = float(row["score"])

    scores_map: dict[str, float] = {}
    judgments_path = run_dir / "judgments.jsonl"
    if judgments_path.is_file():
        judgment_rows = [
            json.loads(line)
            for line in judgments_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if judgment_rows and "correct" in judgment_rows[0] and "backbone" in judgment_rows[0]:
            records = [JudgeRecord(**row) for row in judgment_rows]
            backbones = list(
                manifest.get("judge", {}).get("backbones") or sorted({r.backbone for r in records})
            )
            judge_family = str(manifest.get("judge", {}).get("family", "trio_strict"))
            dataset_sha = str(manifest.get("dataset_sha", ""))
            protocol = str(manifest.get("protocol", UNREGISTERED))
            pred_ids = [p.sample_id for p in predictions] or list(
                dict.fromkeys(r.sample_id for r in records)
            )
            trio, singles = qa_scores_from_records(
                records,
                backbones=backbones,
                dataset_sha=dataset_sha,
                sample_ids=pred_ids,
                protocol=protocol,
            )
            if trio and judge_family == "trio_strict":
                scores_map = {sid: float(sc.value) for sid, sc in trio.items()}
            elif singles:
                first_backbone = next(iter(sorted(singles)))
                scores_map = {sid: float(sc.value) for sid, sc in singles[first_backbone].items()}
        elif judgment_rows and "score" in judgment_rows[0]:
            grouped: dict[str, list[float]] = defaultdict(list)
            for row in judgment_rows:
                grouped[str(row["sample_id"])].append(float(row["score"]))
            scores_map = {sid: sum(vals) / len(vals) for sid, vals in grouped.items()}

    if not scores_map:
        scores_path = run_dir / "scores.json"
        if scores_path.is_file():
            raw_scores = json.loads(scores_path.read_text(encoding="utf-8"))
            if isinstance(raw_scores, dict):
                candidate = raw_scores.get("per_sample", raw_scores)
                if isinstance(candidate, dict):
                    scores_map = {
                        str(k): float(v)
                        for k, v in candidate.items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)
                    }
    if not scores_map and pred_scores:
        scores_map = pred_scores

    if not predictions and not scores_map:
        raise ValueError(f"{run_dir}: no predictions.jsonl or per-sample scores found")
    sample_ids.extend(scores_map.keys())

    ingest_stats: dict[str, float] = {}
    usage = manifest.get("usage")
    if isinstance(usage, dict):
        if isinstance(usage.get("ingest_tokens"), (int, float)):
            ingest_stats["ingest_tokens"] = float(usage["ingest_tokens"])
        if isinstance(usage.get("ingest_latency_ms"), (int, float)):
            ingest_stats["ingest_latency_ms"] = float(usage["ingest_latency_ms"])
    return label, predictions, scores_map, list(dict.fromkeys(sample_ids)), ingest_stats


def compare_runs(run_dirs: Sequence[str | Path]) -> dict[str, Any]:
    """Load multiple bench run directories and build an intersection-paired comparison."""
    if len(run_dirs) < 2:
        raise ValueError("bench compare requires at least two run directories")
    paths = [Path(d) for d in run_dirs]
    loaded = [_load_run_dir_for_comparison(p) for p in paths]

    label_counts: dict[str, int] = defaultdict(int)
    for label, *_ in loaded:
        label_counts[label] += 1

    system_predictions: dict[str, list[Prediction]] = {}
    system_scores: dict[str, dict[str, float]] = {}
    ingest_stats: dict[str, dict[str, float]] = {}
    total_samples: list[str] = []
    run_sources: dict[str, str] = {}

    for path, (label, preds, scores, sids, ingest) in zip(paths, loaded, strict=True):
        key = label if label_counts[label] == 1 else f"{label}:{path.name}"
        if key in system_scores:
            key = str(path.resolve())
        system_predictions[key] = preds
        system_scores[key] = scores
        if ingest:
            ingest_stats[key] = ingest
        total_samples.extend(sids)
        run_sources[key] = str(path)

    comparison = build_paired_comparison(
        system_predictions,
        system_scores,
        total_samples=total_samples,
        ingest_stats=ingest_stats or None,
    )
    comparison["run_dirs"] = run_sources
    return comparison


__all__ = ["build_paired_comparison", "check_gate", "compare_runs", "render_report"]
