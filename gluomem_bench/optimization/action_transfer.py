"""Run fixed native two-by-two action ablations on synthetic histories."""

import argparse
import hashlib
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from time import perf_counter

from dotenv import dotenv_values
from gluomem.context import action_reader
from gluomem.context import previous_evidence

from . import campaign, chrono_gluo, decision_reader, metering
from .chrono_actions import parse_answer
from .chrono_reader import SECRET_PATH, open_ledger, sha

ROOT = decision_reader.ROOT
OUT = ROOT / "transfer-261203/action"
OLD = decision_reader.FRESH
RUN = "dec03-transfer-action-v1"
CAP = 950_000
OUTPUT = 128
ARMS = {
    "incumbent": (False, False),
    "retrieval_only": (True, False),
    "reader_only": (False, True),
    "both": (True, True),
}


def frozen(path, value):
    if path.exists():
        if decision_reader.read(path) != value:
            raise ValueError(f"Frozen manifest differs: {path}")
    else:
        campaign.write_json(path, value)


def freeze():
    def digest(module):
        return decision_reader.digest_file(Path(module.__file__))

    return {
        "arms": {name: list(pair) for name, pair in ARMS.items()},
        "product_candidate_sha256": {
            name: digest(module)
            for name, module in {
                "action_reader": action_reader,
                "previous_evidence": previous_evidence,
            }.items()
        },
        "adapter_sha256": decision_reader.digest_file(Path(__file__)),
        "incumbent_policy_sha256": decision_reader.digest_file(
            decision_reader.OUT / "freeze.json"
        ),
        "model": campaign.STUDENT,
        "cap_microdollars": CAP,
        "output": OUTPUT,
        "packet_bytes": 4096,
        "ingestion": "source_first, local MiniLM, no extraction or cognify",
    }


def pack(corpus, place):
    cfg, embedder, extractors = chrono_gluo.build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    if hasattr(embedder, "_load"):
        embedder._load()
    records = []
    with tempfile.TemporaryDirectory(dir=place) as stores:
        for history in corpus["histories"]:
            hid = history["id"]
            with chrono_gluo.GluoHistory(
                Path(stores) / f"{hid}.mind", cfg, embedder, extractors, history_id=hid
            ) as memory:
                for step in history["steps"]:
                    if step["op"] != "ask":
                        memory.apply(step)
                        continue
                    start = perf_counter()
                    native = memory.retrieve(step)
                    native_ms = (perf_counter() - start) * 1000
                    incumbent = chrono_gluo.pack_evidence(native, 4096)
                    start = perf_counter()
                    prior = previous_evidence.previous_evidence(
                        memory.client, step["query"], subject=step.get("subject"),
                        fields=step["fields"], now_iso=step["time"],
                    )
                    prior_ms = (perf_counter() - start) * 1000
                    known = {item["text"] + "\n" for item in native}
                    extra = "".join(line for line in prior.splitlines(keepends=True) if line not in known)
                    budget = 4096 - len(extra.encode("utf-8"))
                    candidate = extra + chrono_gluo.pack_evidence(native, budget)
                    records.append({
                        "id": step["id"],
                        "incumbent": incumbent,
                        "candidate": candidate,
                        "historical_bytes_added": len(extra.encode("utf-8")),
                        "native_ms": native_ms,
                        "prior_ms": prior_ms,
                    })
    campaign.write_json(place / "packets.json", records)
    return records


def jobs_for(asks, packets):
    old_policy = decision_reader.read(decision_reader.OUT / "freeze.json")["arms"]["ada"]
    jobs, keys = {}, {}
    for row in packets:
        ident = row["id"]
        step = asks[ident]
        ordinary = step.get("kind") == "ordinary"
        for arm, (retrieve, reader) in ARMS.items():
            text = row["candidate" if retrieve else "incumbent"]
            if reader and not ordinary:
                payload = action_reader.build_action_messages(
                    step["query"], argument_names=step["fields"], evidence=text,
                    compact=True, argument_enums=step.get("argument_enums"),
                )
            else:
                policy = decision_reader.BASE if ordinary else old_policy
                payload = decision_reader.payload_for(step, text, policy)
            key = sha([ident, payload])
            jobs[key] = ident, payload
            keys[arm, ident] = key
    return jobs, keys


def live_read(place, phase, jobs, manifest):
    if phase not in {"old", "fresh"}:
        raise ValueError("Only frozen synthetic action phases can use the network")
    ledger = open_ledger(sha(manifest), RUN, CAP)

    def guarded_post(url, body, key):
        if (
            url != "https://openrouter.ai/api/v1/chat/completions"
            or body.get("model") != campaign.STUDENT
            or body.get("provider", {}).get("data_collection") != "deny"
            or body.get("max_tokens") != OUTPUT
        ):
            raise ValueError("Unexpected action transport or model")
        return metering.post_json(url, body, key)

    model = metering.MeteredModel(
        role="student", key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
        model=campaign.STUDENT, rates=campaign.STUDENT_RATES, ledger=ledger, client=guarded_post,
    )
    responses = place / "responses.jsonl"
    receipts = {r["key"]: r for r in decision_reader.read_rows(responses)} if responses.exists() else {}
    with closing(ledger.connect()) as db:
        visited = {r[0] for r in db.execute(
            "SELECT candidate_hash FROM optimization_usage WHERE run=? AND stage=?", (RUN, phase)
        )}
    hashed = {hashlib.sha256(key.encode()).hexdigest() for key in receipts}
    if visited != hashed or not receipts.keys() <= jobs.keys():
        raise RuntimeError("Provider ledger and completed response log differ; reconcile before retry")

    def call(key):
        ident, payload = jobs[key]
        with metering.trace_scope(phase, case_id=ident, candidate=key):
            try:
                answer = model(payload, max_output_tokens=OUTPUT)
                status = "ok"
            except ValueError as error:
                if not str(error).startswith("Incomplete student response; usage charged"):
                    raise
                answer, status = "", "incomplete"
        return {"key": key, "id": ident, "answer": answer, "status": status}

    order = sorted(jobs.keys() - receipts.keys())
    random.Random(18641).shuffle(order)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for offset in range(0, len(order), 2):
            errors = []
            for task in as_completed(pool.submit(call, k) for k in order[offset : offset + 2]):
                try:
                    row = task.result()
                except Exception as error:
                    errors.append(error)
                    continue
                decision_reader.append(responses, row)
                receipts[row["key"]] = row
            if errors:
                raise errors[0]
    with closing(ledger.connect()) as db:
        fees = {
            row[0]: row[1:]
            for row in db.execute(
                "SELECT candidate_hash, calls.id, receipt, elapsed_ms, prompt, completion, actual "
                "FROM calls JOIN optimization_usage USING(id) WHERE run=? AND stage=?",
                (RUN, phase),
            )
        }
    return receipts, fees


def grade(keys, packets, responses, fees, asks, labels):
    records = {r["id"]: r for r in packets}
    results = []
    for (arm, ident), key in keys.items():
        label = labels[ident]
        packet = records[ident]
        retrieved, _ = ARMS[arm]
        ledger_id, receipt, elapsed, prompt, completion, actual = fees[
            hashlib.sha256(key.encode()).hexdigest()
        ]
        response = responses[key]
        metrics = decision_reader.grade_answer(response["answer"], label)
        _, parsed = parse_answer(response["answer"])
        options = asks[ident].get("argument_enums", {})
        invalid_enum = sum(
            name in parsed and parsed[name] is not None and parsed[name] not in allowed
            for name, allowed in options.items()
        ) if isinstance(parsed, dict) else 0
        if invalid_enum:
            metrics.update(success=False, valid_schema=False)
        text = packet["candidate" if retrieved else "incumbent"]
        results.append({
            "arm": arm, "id": ident, "history": label["history"], "task": label["task"],
            "kind": asks[ident].get("kind", "action"),
            "lookup_ms": packet["native_ms"] + (packet["prior_ms"] if retrieved else 0),
            "reader_ms": elapsed, "prompt_tokens": prompt, "completion_tokens": completion,
            "microdollars": actual, "receipt": receipt, "ledger_row": ledger_id, "answer_key": key,
            "answer_status": response["status"], "invalid_enums": invalid_enum,
            "evidence_sha256": hashlib.sha256(text.encode()).hexdigest(),
            **metrics,
        })
    return results


def evaluate(phase, source, manifest, *, offline):
    place = OUT / phase
    place.mkdir(exist_ok=True)
    corpus_path, labels_path = source / "holdout.json", source / "holdout-gold.json"
    corpus = decision_reader.read(corpus_path)
    asks = decision_reader.question_index(corpus)
    packets = (
        decision_reader.read(place / "packets.json")
        if (place / "packets.json").exists()
        else pack(corpus, place)
    )
    if len(packets) != len(asks) or {r["id"] for r in packets} != asks.keys():
        raise ValueError("Invalid packet roster")
    jobs, keys = jobs_for(asks, packets)
    frozen(place / "phase.json", {
        "phase": phase,
        "corpus_sha256": decision_reader.digest_file(corpus_path),
        "evaluator_labels_sha256": decision_reader.digest_file(labels_path),
        "packets_sha256": decision_reader.digest_file(place / "packets.json"),
        "jobs_sha256": sha(jobs),
        "cases": len(asks),
        "distinct_inputs": len(jobs),
    })
    if phase == "old":
        archived = decision_reader.packets_for(OLD / "source-first/packets.jsonl", asks)
        campaign.write_json(place / "archive-comparison.json", {
            "cases": len(asks),
            "changed_packet_ids": [
                row["id"] for row in packets if row["incumbent"] != archived[row["id"]]["text"]
            ],
        })
    if offline:
        return
    try:
        responses, fees = live_read(place, phase, jobs, manifest)
        labels = decision_reader.read(labels_path)
        if labels.keys() != asks.keys():
            raise ValueError("Mismatched evaluator roster")
        results = grade(keys, packets, responses, fees, asks, labels)
        campaign.write_json(place / "scores.json", results)
        campaign.write_json(place / "summary.json", decision_reader.compare(results))
    finally:
        campaign.write_json(OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "old", "fresh"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = freeze()
    freeze_path = OUT / "freeze.json"
    if args.phase != "freeze" and not freeze_path.is_file():
        raise ValueError("Freeze the candidate before reading any evaluation corpus")
    frozen(freeze_path, manifest)
    if args.phase != "freeze":
        source = OLD if args.phase == "old" else OUT.parent / "fresh-actions"
        evaluate(args.phase, source, manifest, offline=args.offline)


if __name__ == "__main__":
    main()
