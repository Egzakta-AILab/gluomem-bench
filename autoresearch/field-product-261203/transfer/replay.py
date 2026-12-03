"""Offline support coverage on previously completed scaled-search panels."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root / "GluoMem"), str(root / "gluomem-bench")]

from gluomem.context.evidence_selection import EvidenceCandidate, select_evidence
from gluomem.context.source_evidence import render_source_context
from gluomem.search.sources import RecallSource
from gluomem_bench.optimization.multitask_controls import has_annotated_support
from gluomem_bench.optimization.multitask_live import dated_units
from gluomem_bench.optimization.multitask_search import _History, _Request, retrieve
from gluomem_bench.optimization.scaled_panels import build_panels


def candidates(case):
    return tuple(
        EvidenceCandidate(
            i, RecallSource(i, case.group, 1, case.group, unit.id, None, None,
                            unit.text, 0, len(unit.text)),
            unit.timestamp.date().isoformat() if unit.timestamp else None,
        )
        for i, unit in enumerate(case.units)
    )


def rendered_baseline(order, rows, budget):
    kept = []
    rendered = ""
    for idx, _ in order:
        candidate = rows[idx]
        pair = (candidate.source, candidate.event_time)
        proposed = render_source_context((*kept, pair))
        if len(proposed.encode("utf-8")) <= budget:
            kept.append(pair)
            rendered = proposed
    return tuple(src.message_id for src, _ in kept), rendered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    roots = parser.parse_args().data_dir
    _, _, validation, confirmation, _ = build_panels(roots, root / "gluomem-bench")
    results = defaultdict(list)
    histories = {}
    for split, cases in (("validation", validation), ("confirmation", confirmation)):
        print("Running " + split, file=sys.stderr, flush=True)
        for count, case in enumerate(filter(has_annotated_support, cases), start=1):
            history_key = id(case.units)
            if history_key not in histories:
                histories[history_key] = (candidates(case), _History(dated_units(case)))
            rows, history = histories[history_key]
            order = _Request(case.query, history).rank(0)
            truth = set(case.support_ids)
            quotes = {item.source.message_id: item.source.verbatim_span for item in rows}
            for budget in (4096, 1536):
                chosen = select_evidence(case.query, rows, max_bytes=budget)
                product_ids = tuple(item.source.message_id for item in chosen.candidates)
                lexical_ids, lexical_rendered = rendered_baseline(order, rows, budget)
                native = retrieve(case.query, history.units, budget_bytes=budget)
                for method, ids, text in (
                    ("pure_selector_source_render", product_ids, chosen.rendered),
                    ("bm25_source_render", lexical_ids, lexical_rendered),
                    ("bm25_native_text", native.ids, native.text),
                ):
                    hits = len(truth.intersection(ids))
                    served = len(text.encode("utf-8"))
                    quote_bytes = sum(len(quotes[i].encode("utf-8")) for i in ids)
                    assert served <= budget
                    results[split, case.dataset, str(budget), method].append(
                        (hits == len(truth), bool(hits), hits / len(truth), served,
                         served - quote_bytes)
                    )
            if count % 25 == 0:
                print(f"{split}: {count}", file=sys.stderr, flush=True)
    summary = {
        "/".join(key): dict(
            cases=len(values),
            complete=sum(row[0] for row in values),
            any=sum(row[1] for row in values),
            mean_support_fraction=round(fmean(row[2] for row in values), 4),
            mean_rendered_bytes=round(fmean(row[3] for row in values), 1),
            mean_overhead_bytes=round(fmean(row[4] for row in values), 1),
        )
        for key, values in sorted(results.items())
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
