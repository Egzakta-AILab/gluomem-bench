"""Optimize decision instructions and lossless presentation on a frozen memory packet."""

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from statistics import fmean

from dotenv import dotenv_values

from . import campaign, chrono_gluo, metering, scaled_ada
from .chrono_actions import _grade_parsed, messages, parse_answer
from .chrono_policies import _AggregateLedger, _panel, gepa_search, policy_key, random_search
from .chrono_reader import open_ledger, sha
from .field_trial import action_request

ROOT = Path(__file__).resolve().parents[2] / "autoresearch"
OUT = ROOT / "decision-reader-261203"
TRAIN = ROOT / "chrono-product-261203"
REGRESSION = ROOT / "field-product-261203"
FRESH = OUT / "holdout-fresh"
RUN = "dec03-decision-reader-v1"
CAP = 3_600_000
SEED = 689147
ATTEMPTS = 5
MAX_OUTPUT = 128

GENERIC = (
    "Read the request first. For each requested item, use the request’s explicit choices and "
    "the evidence that applies to the named entity, occasion, and time. Apply a later change "
    "only to the part it changes. Keep independently supported details. Distinguish decisions "
    "and observations from suggestions and examples. If the applicable evidence is missing or "
    "the ambiguity cannot be resolved, use the requested unknown response. Follow the requested "
    "output format."
)
AUTHORITY = {
    "incumbent": "",
    "scope": (
        "Resolve each requested value independently. Direct current-request instructions control "
        "the current action. Match stored evidence to the entity, audience, conditions, and time "
        "specified in the request. Leave unsupported fields unknown."
    ),
    "generic": GENERIC,
}
TEMPORAL = {
    "incumbent": "",
    "changes": (
        "Use timestamps and the content of the records to identify the applicable state. A later "
        "change supersedes only the choices it changes and only within its scope. A request for an "
        "older state uses evidence from that state. Never restore a withdrawn choice."
    ),
    "exceptions": (
        "A specific applicable exception wins over a general rule for its stated occasion. "
        "Resolve references across turns. Preserve eligible independent facts when one detail "
        "changes or becomes unknown."
    ),
}
PRESENTATION = {
    "native": "Unchanged JSON string with records in native retrieval order.",
    "lines": "Lossless JSON list of the original evidence lines, in native order.",
}
SPACE = {
    "authority": tuple(AUTHORITY),
    "temporal": tuple(TEMPORAL),
    "presentation": tuple(PRESENTATION),
}
BASE = {field: options[0] for field, options in SPACE.items()}
MANUAL = BASE | {"authority": "generic"}
SPEC = {"authority": AUTHORITY, "temporal": TEMPORAL, "presentation": PRESENTATION}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append(path, row):
    with path.open("a", encoding="utf-8") as handle:
        print(json.dumps(row, ensure_ascii=False), file=handle, flush=True)


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def question_index(panel):
    result = {}
    for history in panel["histories"]:
        for step in history["steps"]:
            if step["op"] == "ask":
                if step["id"] in result:
                    raise ValueError("Duplicate question ID")
                result[step["id"]] = step
    return result


def instruction_for(policy):
    base = messages("", "")[0]["content"].split("\n", 1)[0]
    return " ".join(
        text
        for text in [base, AUTHORITY[policy["authority"]], TEMPORAL[policy["temporal"]]]
        if text
    )


def payload_for(step, packet, policy):
    query = action_request(step)
    if step.get("kind") == "ordinary":
        query += (
            ' This is an ordinary question. Put the shortest supported answer in the "answer" '
            "field, or null when unknown."
        )
    result = messages(query, packet, instruction_for(policy))
    if policy["presentation"] == "lines":
        result[1]["content"] = json.dumps(
            {"request": query, "memory": packet.splitlines(keepends=True)}, ensure_ascii=False
        )
    return result


def grade_answer(answer, label, *, legacy=False):
    raw, parsed = parse_answer(answer)
    result = _grade_parsed(raw, parsed, label, legacy=legacy)
    values = label["values"]
    parsed = parsed if isinstance(parsed, dict) else {}
    return result | {
        "correct_unknowns": sum(
            value is None and k in parsed and parsed[k] is None for k, value in values.items()
        ),
        "unknown_slots": sum(value is None for value in values.values()),
        "false_abstentions": sum(
            value is not None and k in parsed and parsed[k] is None for k, value in values.items()
        ),
        "unsafe_fills": sum(
            value is None and k in parsed and parsed[k] is not None for k, value in values.items()
        ),
    }


def summary(rows):
    fields = (
        "success",
        "valid_schema",
        "correct_slots",
        "slots",
        "stale_or_withdrawn_output",
        "correct_unknowns",
        "unknown_slots",
        "false_abstentions",
        "unsafe_fills",
    )
    return {"count": len(rows)} | {field: sum(r[field] for r in rows) for field in fields}


def packets_for(path, questions):
    records = {}
    for row in read_rows(path):
        if row["id"] in questions:
            if row["id"] in records or row["status"] != "ok":
                raise ValueError("Duplicate or unavailable evidence packet")
            records[row["id"]] = row
    if records.keys() != questions.keys():
        raise ValueError("Packet file does not cover frozen questions")
    return records


def acquire_training():
    import tempfile

    panel = read(TRAIN / "train.json")
    selected = _panel(panel["histories"], 24, SEED)
    cfg, embedder, extractors = chrono_gluo.build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    packets = []
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        for history in panel["histories"]:
            hid = history["id"]
            with chrono_gluo.GluoHistory(
                Path(temp) / (hid + ".mind"), cfg, embedder, extractors, history_id=hid
            ) as memory:
                for step in history["steps"]:
                    if step["op"] != "ask":
                        memory.apply(step)
                    elif step["id"] in selected:
                        start = time.perf_counter()
                        text = chrono_gluo.pack_evidence(memory.retrieve(step))
                        packets.append(
                            {
                                "id": step["id"],
                                "text": text,
                                "status": "ok",
                                "latency_ms": (time.perf_counter() - start) * 1000,
                            },
                        )
    with (OUT / "train-packets.jsonl").open("w", encoding="utf-8") as stream:
        for row in packets:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    campaign.write_json(OUT / "train-selection.json", list(selected))


class Runner:
    def __init__(self, split, ledger, credential):
        self.split = split
        self.ledger = ledger
        self.requests = OUT / f"{split}-requests.jsonl"
        self.receipts = OUT / f"{split}-receipts.jsonl"
        self.cache = (
            {r["key"]: r for r in read_rows(self.receipts)} if self.receipts.exists() else {}
        )
        if self.requests.exists():
            started = {r["key"] for r in read_rows(self.requests)}
            if started - self.cache.keys():
                raise RuntimeError("Unsettled dispatch. Reconcile provider ledger before resuming.")
        self.model = metering.MeteredModel(
            role="student",
            key=credential,
            model=campaign.STUDENT,
            rates=campaign.STUDENT_RATES,
            ledger=ledger,
            client=metering.post_json,
        )

    def answer(self, asks, packets, arms):
        states, jobs = {}, {}
        for arm, policy in arms.items():
            for ident, step in asks.items():
                payload = payload_for(step, packets[ident]["text"], policy)
                token = sha([ident, payload])
                states[arm, ident] = token
                if token not in self.cache:
                    jobs[token] = (ident, payload)
        ordered = list(jobs.items())
        random.Random(SEED).shuffle(ordered)

        def invoke(entry):
            token, (ident, payload) = entry
            try:
                with metering.trace_scope(self.split, case_id=ident, candidate=token):
                    answer = self.model(payload, max_output_tokens=MAX_OUTPUT)
            except ValueError as error:
                if not str(error).startswith("Incomplete student response; usage charged"):
                    raise
                return {"key": token, "id": ident, "answer": "", "status": "incomplete"}
            return {"key": token, "id": ident, "answer": answer, "status": "ok"}

        with ThreadPoolExecutor(max_workers=3) as pool:
            for index in range(0, len(ordered), 3):
                batch = ordered[index : index + 3]
                for token, (ident, payload) in batch:
                    append(self.requests, {"key": token, "id": ident, "messages": payload})
                pending = [pool.submit(invoke, entry) for entry in batch]
                errors = []
                for task in pending:
                    try:
                        response = task.result()
                    except Exception as error:
                        errors.append(error)
                        continue
                    append(self.receipts, response)
                    self.cache[response["key"]] = response
                if errors:
                    raise errors[0]
        return states

    def grade(self, states, asks, packets, gold):
        with closing(self.ledger.connect()) as connection:
            ledger_rows = connection.execute(
                """SELECT candidate_hash, calls.id, receipt, elapsed_ms, prompt, completion, actual
                     FROM optimization_usage JOIN calls USING(id)
                     WHERE run=? AND stage=?""",
                (RUN, self.split),
            ).fetchall()
        receipts = {r[0]: r[1:] for r in ledger_rows}
        results = []
        for (arm, ident), key in states.items():
            label = gold[ident]
            key_hash = hashlib.sha256(key.encode()).hexdigest()
            row, receipt, latency, inputs, outputs, cost = receipts[key_hash]
            assert receipt is not None
            response = self.cache[key]
            packet = packets[ident]
            results.append(
                {
                    "arm": arm,
                    "id": ident,
                    "history": label["history"],
                    "task": label["task"],
                    "kind": asks[ident].get("kind", "action"),
                    "response_key": key,
                    "receipt": receipt,
                    "ledger_row": row,
                    "answer_status": response["status"],
                    "reader_ms": latency,
                    "lookup_ms": packet["latency_ms"],
                    "prompt_tokens": inputs,
                    "completion_tokens": outputs,
                    "microdollars": cost,
                    "evidence_sha256": hashlib.sha256(packet["text"].encode()).hexdigest(),
                }
                | grade_answer(response["answer"], label)
            )
        return results


def reflect(ledger, credential, parent, feedback, attempted):
    payload = policy_key(
        {"space": SPEC, "parent": parent, "aggregate": feedback, "seen": attempted}
    )
    prompts = [
        {
            "role": "system",
            "content": (
                "Choose a previously unmeasured generic decision-reader policy. Improve exact "
                "memory tasks while avoiding stale outputs and unsupported fills. Return only a "
                "JSON object keyed authority, temporal, presentation with listed option IDs."
            ),
        },
        {"role": "user", "content": payload},
    ]
    output = 768
    size = len(policy_key(prompts).encode())
    if size > 16_384:
        raise ValueError("Reflection envelope exceeded")
    teacher_ledger = _AggregateLedger(
        ledger, campaign.TEACHER_RATES.charge(size * 8 + 8192, output)
    )
    teacher = metering.MeteredModel(
        role="teacher",
        key=credential,
        model=campaign.TEACHER,
        rates=campaign.TEACHER_RATES,
        ledger=teacher_ledger,
        client=metering.post_json,
    )
    try:
        with metering.trace_scope("decision.reflect", candidate=policy_key(parent)):
            answer = teacher(prompts, max_output_tokens=output)
    except ValueError as error:
        if not str(error).startswith("Incomplete teacher response; usage charged"):
            raise
        append(OUT / "reflection.jsonl", {"parent": parent, "status": "incomplete"})
        return None
    append(OUT / "reflection.jsonl", {"parent": parent, "status": "ok", "answer": answer})
    try:
        return json.loads(answer.strip().removeprefix("```json").removesuffix("```"))
    except ValueError:
        return None


def train(ledger, secrets):
    asks = question_index(read(TRAIN / "train.json"))
    asks = {ident: asks[ident] for ident in read(OUT / "train-selection.json")}
    all_gold = read(TRAIN / "train-gold.json")
    gold = {ident: all_gold[ident] for ident in asks}
    asks = {ident: step | {"fields": list(gold[ident]["values"])} for ident, step in asks.items()}
    packets = packets_for(OUT / "train-packets.jsonl", asks)
    runner = Runner("train", ledger, secrets["OPENROUTER_API_KEY"])
    reports = {}
    detailed = {}

    def evaluate(policy):
        key = policy_key(policy)
        if key not in reports:
            outcomes = runner.grade(
                runner.answer(asks, packets, {"candidate": policy}), asks, packets, gold
            )
            detailed[key] = summary(outcomes)
            groups = defaultdict(list)
            for row in outcomes:
                groups[row["task"]].append(row)

            def fitness(rows):
                return fmean(
                    0.65 * r["success"]
                    + 0.20 * (not r["stale_or_withdrawn_output"])
                    + 0.15 * (r["unsafe_fills"] == 0)
                    for r in rows
                )

            strata = []
            for task, members in sorted(groups.items()):
                counts = summary(members)
                strata.append(
                    {
                        "dataset": "chronological",
                        "task": task,
                        "fitness": fitness(members),
                        **counts,
                        "empty_packets": sum(not packets[r["id"]]["text"] for r in members),
                        "stale_answers": counts["stale_or_withdrawn_output"],
                    }
                )
            reports[key] = {"fitness": fitness(outcomes), "strata": strata}
            append(
                OUT / "training-evaluations.jsonl",
                {
                    "policy": policy,
                    **reports[key],
                    "outcomes": outcomes,
                },
            )
            print(f"Measured policy {len(reports)} at {reports[key]['fitness']:.3f}", flush=True)
        return reports[key]

    def proposal(parent, feedback, measured):
        return reflect(
            ledger,
            secrets["OPENAI_API_KEY"],
            parent,
            feedback,
            [json.loads(key) for key in measured],
        )

    methods = {
        "gepa": lambda: gepa_search(BASE, SPACE, evaluate, proposal, attempts=ATTEMPTS, seed=SEED),
        "ada": lambda: scaled_ada.search(BASE, SPACE, evaluate, attempts=ATTEMPTS, seed=SEED),
        "random": lambda: random_search(BASE, SPACE, evaluate, attempts=ATTEMPTS, seed=SEED),
    }
    evaluate(MANUAL)
    finalists = {"incumbent": BASE, "manual": MANUAL}
    for method, optimize in methods.items():
        report = optimize()
        campaign.write_json(OUT / f"{method}.json", report)
        assert len(report["evaluations"]) == ATTEMPTS
        # Nominate the best measured changed candidate even when the seed wins on train.
        challengers = [r for r in report["evaluations"] if r["policy"] != BASE]
        winner = max(challengers, key=lambda r: r["fitness"])["policy"]
        finalists[method] = winner
    campaign.write_json(
        OUT / "freeze.json",
        {
            "arms": finalists,
            "instructions": {n: instruction_for(p) for n, p in finalists.items()},
            "spec": SPEC,
            "train_ids": list(asks),
            "train_hashes": {n: digest_file(TRAIN / n) for n in ("train.json", "train-gold.json")},
            "packet_hash": digest_file(OUT / "train-packets.jsonl"),
            "training_summaries": detailed,
            "source_sha256": digest_file(Path(__file__)),
            "selection": "Best changed policy per optimizer on training fitness; first wins ties.",
        },
    )


def compare(results):
    arms = defaultdict(dict)
    for row in results:
        arms[row["arm"]][row["id"]] = row

    def p95(values):
        items = sorted(values)
        return items[(len(items) * 95 + 99) // 100 - 1]

    def paired(incumbent, challenger):
        wins, losses, harms, groups = [], [], [], defaultdict(list)
        for ident, left in incumbent.items():
            right = challenger[ident]
            delta = int(right["success"]) - int(left["success"])
            if delta:
                (wins if delta > 0 else losses).append(ident)
            if right["unsafe_fills"] > left["unsafe_fills"] or (
                right["stale_or_withdrawn_output"] and not left["stale_or_withdrawn_output"]
            ):
                harms.append(ident)
            groups[left["history"]].append(delta)
        history_ids = sorted(groups)
        rng = random.Random(SEED)
        changes = sorted(
            fmean(
                delta for h in rng.choices(history_ids, k=len(history_ids)) for delta in groups[h]
            )
            for _ in range(4000)
        )
        return {
            "gains": wins,
            "losses": losses,
            "new_harm_ids": harms,
            "history_bootstrap_95": [changes[100], changes[3899]],
        }

    return {
        name: summary(list(items.values()))
        | {
            "by_kind": {
                kind: summary([r for r in items.values() if r["kind"] == kind])
                for kind in sorted({r["kind"] for r in items.values()})
            },
            "by_task": {
                task: summary([r for r in items.values() if r["task"] == task])
                for task in sorted({r["task"] for r in items.values()})
            },
            "prompt_tokens": sum(r["prompt_tokens"] for r in items.values()),
            "completion_tokens": sum(r["completion_tokens"] for r in items.values()),
            "model_microdollars": sum(r["microdollars"] for r in items.values()),
            "lookup_p95_ms": p95([r["lookup_ms"] for r in items.values()]),
            "reader_p95_ms": p95([r["reader_ms"] for r in items.values()]),
            "lookup_reader_p95_ms": p95([r["lookup_ms"] + r["reader_ms"] for r in items.values()]),
            "paired": paired(arms["incumbent"], items),
        }
        for name, items in arms.items()
    }


def evaluate_split(split, directory, ledger, secrets):
    freeze = read(OUT / "freeze.json")
    if freeze["source_sha256"] != digest_file(Path(__file__)):
        raise ValueError("Frozen reader code changed")
    asks = question_index(read(directory / "holdout.json"))
    path = directory / "source-first/packets.jsonl"
    packet_rows = packets_for(path, asks)
    runner = Runner(split, ledger, secrets["OPENROUTER_API_KEY"])
    if split == "regression":
        previous = {r["key"] for r in read_rows(directory / "reader-with-schema/trials.jsonl")}
        if not all(
            sha([ident, payload_for(step, packet_rows[ident]["text"], BASE)]) in previous
            for ident, step in asks.items()
        ):
            raise ValueError("Incumbent payload differs from the original source-first trial")
    campaign.write_json(
        OUT / f"{split}-manifest.json",
        {
            "panel_sha256": digest_file(directory / "holdout.json"),
            "packets_sha256": digest_file(path),
            "arm_freeze_sha256": digest_file(OUT / "freeze.json"),
            "cases": len(asks),
        },
    )
    states = runner.answer(asks, packet_rows, freeze["arms"])
    gold = read(directory / "holdout-gold.json")
    assert gold.keys() == asks.keys()
    results = runner.grade(states, asks, packet_rows, gold)
    campaign.write_json(OUT / f"{split}-scores.json", results)
    campaign.write_json(OUT / f"{split}-summary.json", compare(results))
    print(f"Completed {split}: {len(results)} arm-queries / {len(set(states.values()))} calls")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pack", "train", "regression", "fresh"))
    stage = p.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "pack":
        acquire_training()
        return
    secret_path = ROOT.parents[2] / ".env.local"
    secrets = dotenv_values(secret_path, interpolate=False)
    manifest = {
        "student": campaign.STUDENT,
        "teacher": campaign.TEACHER,
        "cap_micros": CAP,
        "seed": SEED,
        "attempts": ATTEMPTS,
        "space": SPEC,
        "max_output": MAX_OUTPUT,
    }
    campaign.write_json(OUT / "manifest.json", manifest)
    ledger = open_ledger(sha(manifest), RUN, CAP)
    try:
        if stage == "train":
            train(ledger, secrets)
        else:
            evaluate_split(stage, REGRESSION if stage == "regression" else FRESH, ledger, secrets)
    finally:
        campaign.write_json(
            OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN)
        )


if __name__ == "__main__":
    main()

