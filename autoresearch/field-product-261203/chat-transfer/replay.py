"""Frozen conversational transfer replay through the native product and matched reader."""

import hashlib
import json
import os
import re
import statistics
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values

from gluomem_bench.optimization import campaign, chrono_gluo, metering

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay_incumbent import emit
from replay_source_first import RejectModelCalls

RUN = "dec03-field-chat-transfer"
ARMS = ("incumbent", "source_no_hints", "source_tool_fields", "source_hybrid_cited")
STYLE = (
    "Use the archived conversation below and the request to do the requested action. "
    "Apply newer user choices when they change older choices. Keep other still-applicable details. "
    "Never invent missing values. For an action return one JSON object with exactly the supplied "
    "field names, using null for any value you cannot verify. For other requests return an object "
    "with an answer string, "
    "or null as the answer if the conversation does not establish it. Return valid JSON only."
)


def text_for(replay, question, arm):
    if arm == "incumbent":
        return chrono_gluo.pack_evidence(replay.retrieve(question))
    fields = question["fields"] if arm == "source_tool_fields" else ()
    return replay.client.recall_evidence(question["query"], fields=fields, max_bytes=1536).rendered


def ingest(replay, step):
    ref = "chat-transfer:" + step["id"]
    result = replay.client.ingest_event(
        event_id=step["id"],
        revision=1,
        source_ref=ref,
        source_type="chat_turn",
        messages=step["messages"],
        event_time=step["time"],
    )
    replay._source_ids[ref] = step["id"]
    replay._active[step["id"]] = {ref}
    return result.model_dump(mode="json")


def acquire(panel, out, meter):
    cfg, encoder, extractors = chrono_gluo.build_runtime("live", meter=meter)
    source_cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    if hasattr(encoder, "_load"):
        encoder._load()
    packets = {}
    hybrid_results = {}
    with (
        tempfile.TemporaryDirectory(dir=out) as tmp,
        (out / "packets.jsonl").open("w", encoding="utf-8") as packet_stream,
        (out / "writes.jsonl").open("w", encoding="utf-8") as write_stream,
        (out / "source-hybrid-native.jsonl").open("w", encoding="utf-8") as native_stream,
    ):
        for history in panel["histories"]:
            hid = history["id"]
            with (
                chrono_gluo.GluoHistory(
                    Path(tmp) / (hid + "-native.mind"), cfg, encoder, extractors, history_id=hid
                ) as incumbent,
                chrono_gluo.GluoHistory(
                    Path(tmp) / (hid + "-source.mind"),
                    source_cfg,
                    encoder,
                    RejectModelCalls(),
                    history_id=hid,
                ) as source,
            ):
                for step in history["steps"]:
                    if step["op"] == "turn":
                        for arm, replay in (("incumbent", incumbent), ("source_first", source)):
                            started = perf_counter()
                            with metering.trace_scope("chat-write-" + arm, case_id=step["id"]):
                                receipt = ingest(replay, step)
                            emit(
                                write_stream,
                                arm=arm,
                                id=step["id"],
                                latency_ms=(perf_counter() - started) * 1000,
                                result=receipt,
                            )
                        continue
                    started = perf_counter()
                    native = source.client.recall(
                        step["query"], now_iso=step["time"], include_sources=True
                    )
                    native_ms = (perf_counter() - started) * 1000
                    emit(
                        native_stream,
                        id=step["id"],
                        latency_ms=native_ms,
                        response=native.model_dump(mode="json"),
                    )
                    hybrid_results[step["id"]] = (native, native_ms)
                    for arm in ARMS[:-1]:
                        started = perf_counter()
                        target = incumbent if arm == "incumbent" else source
                        try:
                            text = text_for(target, step, arm)
                            status, error = "ok", None
                        except Exception as exc:
                            text, status, error = "", "error", str(exc)
                        row = dict(
                            arm=arm,
                            id=step["id"],
                            text=text,
                            status=status,
                            error=error,
                            latency_ms=(perf_counter() - started) * 1000,
                        )
                        emit(packet_stream, **row)
                        packets[(step["id"], arm)] = row
            print("acquired", hid, flush=True)
        from gluomem.context.cited_evidence import render_cited_recall

        for case, (response, native_ms) in hybrid_results.items():
            started = perf_counter()
            rendered = render_cited_recall(response, max_bytes=1536)
            row = dict(
                arm=ARMS[-1],
                id=case,
                text=rendered.rendered,
                status="ok",
                error=None,
                latency_ms=native_ms + (perf_counter() - started) * 1000,
            )
            emit(packet_stream, **row)
            packets[(case, ARMS[-1])] = row
    return packets


def read_one(meter, question, evidence):
    started = perf_counter()
    try:
        request = question["query"]
        if question["fields"]:
            request += "\nAction fields: " + ", ".join(question["fields"])
        messages = [
            {"role": "system", "content": STYLE},
            {"role": "user", "content": f"Archived conversation\n{evidence}\n\nRequest\n{request}"},
        ]
        with metering.trace_scope("chat-reader", case_id=question["id"]):
            output = meter(messages, max_output_tokens=256)
        candidate = output.strip()
        if candidate.startswith("```"):
            candidate = re.sub(r"^\`\`\`(?:json)?\s*|\s*\`\`\`$", "", candidate)
        answer = json.loads(candidate)
        if not isinstance(answer, dict):
            raise ValueError("Reader did not return a JSON object")
        return dict(
            status="ok", output=output, answer=answer, latency_ms=(perf_counter() - started) * 1000
        )
    except Exception as exc:
        return dict(
            status="error",
            error=f"{type(exc).__name__}: {exc}",
            output=locals().get("output"),
            answer={},
            latency_ms=(perf_counter() - started) * 1000,
        )


def normal(value):
    if isinstance(value, str):
        return " ".join(value.casefold().strip().split())
    return value


def matches(answer, label):
    if label["kind"] == "action":
        want = label["values"]
        return set(answer) == set(want) and all(
            type(answer[k]) is type(v) and normal(answer[k]) == normal(v) for k, v in want.items()
        )
    if set(answer) != {"answer"}:
        return False
    if label["kind"] == "null":
        return answer["answer"] is None
    return isinstance(answer["answer"], str) and all(
        term in normal(answer["answer"]) for term in label["mentions"]
    )


def read_panel(meter, panel, packets, gold, out):
    asks = {s["id"]: s for h in panel["histories"] for s in h["steps"] if s["op"] == "ask"}
    with (
        ThreadPoolExecutor(max_workers=3) as pool,
        (out / "trials.jsonl").open("w", encoding="utf-8") as sink,
    ):
        futures = {}
        details = []
        for (case, arm), packet in packets.items():
            key = (case, packet["text"])
            if key not in futures:
                futures[key] = pool.submit(read_one, meter, asks[case], packet["text"])
            details.append((case, arm, key, packet))
        outcomes = []
        for case, arm, key, packet in details:
            response = futures[key].result()
            label = gold[case]
            outcome = dict(
                id=case,
                arm=arm,
                kind=label["kind"],
                retrieval_ms=packet["latency_ms"],
                packet_bytes=len(packet["text"].encode()),
                **response,
            )
            outcome["correct"] = response["status"] == "ok" and matches(response["answer"], label)
            emit(sink, **outcome)
            outcomes.append(outcome)
    summary = {"reader_unique_calls": len(futures), "arms": {}}
    for arm in ARMS:
        rows = [r for r in outcomes if r["arm"] == arm]
        summary["arms"][arm] = {
            kind: {
                "correct": sum(r["correct"] for r in rows if r["kind"] == kind),
                "total": sum(r["kind"] == kind for r in rows),
            }
            for kind in ("action", "mention", "null")
        } | {
            "retrieval_median_ms": statistics.median(r["retrieval_ms"] for r in rows),
            "reader_median_ms": statistics.median(r["latency_ms"] for r in rows),
            "packet_bytes_mean": statistics.mean(r["packet_bytes"] for r in rows),
            "reader_errors": sum(r["status"] != "ok" for r in rows),
            "failures": [
                {"id": r["id"], "expected": gold[r["id"]], "answer": r["answer"]}
                for r in rows
                if not r["correct"]
            ],
        }
    campaign.write_json(out / "scores.json", summary)


def main():
    key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(
        campaign.HERE.parents[3] / ".env.local"
    ).get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY is required")
    os.environ["OPENROUTER_API_KEY"] = key
    inputs = {name: (HERE / name).read_bytes() for name in ("panel.json", "gold.json")}
    hashes = {name: hashlib.sha256(value).hexdigest() for name, value in inputs.items()}
    assert hashes == json.loads((HERE / "freeze.json").read_bytes())["hashes"]
    out = HERE / "live"
    out.mkdir(exist_ok=False)
    ledger = metering.Ledger(
        campaign.DEFAULT_LEDGER, RUN, metering.micros(1.75), hashes["panel.json"]
    )
    meter = metering.MeteredModel(
        role="student",
        key=key,
        model=metering.STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=metering.post_json,
    )
    try:
        panel = json.loads(inputs["panel.json"])
        packets = acquire(panel, out, meter)
        read_panel(meter, panel, packets, json.loads(inputs["gold.json"]), out)
    finally:
        campaign.write_json(
            out / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )


if __name__ == "__main__":
    main()
