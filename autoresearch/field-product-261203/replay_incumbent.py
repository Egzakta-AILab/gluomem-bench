"""Replay the frozen field panel through native product writes and hybrid recall."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
from gluomem.timeutil import now_utc_iso, utc_key
from gluomem.search.sources import load_recall_sources
from gluomem_bench.optimization import campaign, chrono_gluo, metering

HERE = Path(__file__).resolve().parent
RUN = "dec03-field-incumbent-live"
HISTORICAL_REQUEST = re.compile(
    r"\b(?:before (?:it changed|the cabinet change)|initially|old version|previously|used to)\b",
    re.IGNORECASE,
)


def historical_request(query):
    return bool(HISTORICAL_REQUEST.search(query))


def emit(stream, **row):
    print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)


def collect_witnesses(replay, question):
    frames = replay.eligible()
    witnesses = load_recall_sources(
        replay.client.db.backend, [frame.id for frame in frames], scope=replay.scope,
        now_key=max(utc_key(question["time"]), utc_key(now_utc_iso())),
    )
    current = replay._items(
        [(frame, witnesses.get(frame.id, [])) for frame in frames], verified_only=True,
    )
    historical = replay._historical(question)
    return [
        {**item, "status": status}
        for status, items in [("current", current), ("historical", historical)]
        for item in items
    ]


def collect_packets(replay, question, packets, selectors):
    started = perf_counter()
    evidence = replay.retrieve(question)
    emit(packets, id=question["id"], text=chrono_gluo.pack_evidence(evidence),
         latency_ms=(perf_counter()-started)*1000, status="ok", evidence=evidence)
    started = perf_counter()
    try:
        selection = replay.client.recall_evidence(
            question["query"], fields=question["fields"], subject=question.get("subject"),
            include_history=historical_request(question["query"]), max_bytes=1536,
        )
        emit(selectors, id=question["id"], text=selection.rendered, status="ok",
             latency_ms=(perf_counter()-started)*1000)
    except Exception as error:
        emit(selectors, id=question["id"], text="", status="error", error=str(error),
             latency_ms=(perf_counter()-started)*1000)


def replay_panel(panel, out, *, mode, meter=None):
    chrono_gluo.HISTORICAL_REQUEST = HISTORICAL_REQUEST
    cfg, embedder, extractors = chrono_gluo.build_runtime(mode, meter=meter)
    if hasattr(embedder, "_load"):
        embedder._load()
    with (
        tempfile.TemporaryDirectory(dir=out) as databases,
        (out / "packets.jsonl").open("w", encoding="utf-8") as packets,
        (out / "sources.jsonl").open("w", encoding="utf-8") as sources,
        (out / "field.jsonl").open("w", encoding="utf-8") as selectors,
        (out / "writes.jsonl").open("w", encoding="utf-8") as writes,
    ):
        for history in panel["histories"]:
            hid = history["id"]
            store = Path(databases) / (hid + ".mind")
            with chrono_gluo.GluoHistory(store, cfg, embedder, extractors, history_id=hid) as replay:
                for step in history["steps"]:
                    if step["op"] == "ask":
                        collect_packets(replay, step, packets, selectors)
                        emit(sources, id=step["id"], time=step["time"],
                             evidence=collect_witnesses(replay, step))
                        continue
                    started = perf_counter()
                    with metering.trace_scope("native-field-write", case_id=hid):
                        receipt = replay.apply(step)
                    emit(writes, history_id=hid, step=step["op"], source=step["source"],
                         time=step["time"], latency_ms=(perf_counter()-started)*1000,
                         result=receipt)
            files = {p.name: p.stat().st_size for p in store.parent.glob(store.name + "*")}
            emit(writes, history_id=hid, store_bytes=sum(files.values()), files=files)
            print(hid, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    out = HERE / ("baseline-preflight" if args.fake else "baseline")
    corpus = (HERE / "holdout.json").read_bytes()
    if args.fake:
        out.mkdir(exist_ok=False)
        replay_panel(json.loads(corpus), out, mode="fake")
        return
    key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(
        campaign.HERE.parents[3] / ".env.local"
    ).get("OPENROUTER_API_KEY")
    if not key:
        parser.error("OPENROUTER_API_KEY is required")
    os.environ["OPENROUTER_API_KEY"] = key
    out.mkdir(exist_ok=False)
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER, RUN, metering.micros(1.50), hashlib.sha256(corpus).hexdigest(),
    )
    meter = metering.MeteredModel(
        role="student", key=key, model=metering.STUDENT, rates=campaign.STUDENT_RATES,
        ledger=ledger, client=metering.post_json,
    )
    try:
        replay_panel(json.loads(corpus), out, mode="live", meter=meter)
    finally:
        campaign.write_json(out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN))


if __name__ == "__main__":
    main()


