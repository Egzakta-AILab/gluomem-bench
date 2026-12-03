"""Read additional original requests from the exact unified native source panel."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import shutil
import socket
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
from itertools import combinations
from pathlib import Path
from statistics import fmean
from time import perf_counter
from types import SimpleNamespace

from dotenv import dotenv_values

from gluomem_bench.bench.comparison_backends import CogneeSettings
from gluomem_bench.bench.mem0 import close_mem0_memory

from . import campaign, chrono_gluo, metering, unified_public
from .action_transfer_resume import BoundedActionModel
from .chrono_reader import SECRET_PATH, open_ledger, read_json, rows, sha
from .decision_reader import append
from .multitask_grading import build_grader
from .multitask_live import SEED, key, messages
from .scale_native_replay import OUT, ROUTE, p95
from .scaled_campaign_report import _meter_rows

ARMS = ("gluo", "mem0", "cognee")
RUN = "dec03-scale-native-expanded"
CAP = 1_450_000
PUBLIC = unified_public.OUT
PRIVATE = OUT / "acquired-packets.local.jsonl"


def roster():
    original = read_json(PUBLIC / "freeze.json")
    corpus = read_json(PUBLIC / "inputs/holdout.json")
    if sha(corpus) != original["corpus_hash"]:
        raise ValueError("Unified source contract changed")
    excluded = {(x["dataset"], x["example"]) for x in original["cases"].values()}
    counts = Counter()
    panel = OUT.parent / "retrieval/answer-plan.json"
    shared = set()
    if panel.is_file():
        records = read_json(panel)["requests"]
        shared = {(r["dataset"], r.get("example", r.get("id"))) for r in records}
    cases = {}
    groups = unified_public.source_groups(
        unified_public.build_panels(unified_public.ROOTS, unified_public.BENCH)[3]
    )
    for family in original["families"]:
        dataset = family["dataset"]
        equivalent = [
            group
            for group in groups
            if group[0].dataset == dataset
            and group[0].group == family["group"]
            and any(
                (c.dataset, c.id)
                in {(r["dataset"], r["example"]) for r in original["cases"].values()}
                for c in group
            )
        ]
        if len(equivalent) != 1:
            raise ValueError(f"Missing or ambiguous source group for {dataset}")
        for c in sorted(equivalent[0], key=lambda row: row.id):
            if (c.dataset, c.id) in excluded:
                continue
            counts[dataset] += 1
            cases[f"x{len(cases) + 1:03}"] = c
    if not 0 < len(cases) <= 110:
        raise ValueError("Additional matched roster outside expected bound")
    plan = dict(
        dataset_counts=dict(counts),
        inherited_freeze=sha(original),
        cap_microusd=CAP,
        model=campaign.STUDENT,
        max_evidence_bytes=4096,
        shared_with_retrieval=sum((c.dataset, c.id) in shared for c in cases.values()),
        cases={ident: asdict(key(case)) for ident, case in cases.items()},
    )
    path = OUT / "expanded-native-freeze.json"
    if path.exists() and read_json(path) != plan:
        raise ValueError("Expanded panel changed")
    campaign.write_json(path, plan)
    for history in corpus["histories"]:
        family = history["id"].removeprefix("public-")
        for ident, c in cases.items():
            if family == c.dataset:
                # The original history has fixed writes and then asks only. The prior ask
                # time also serves as the synthetic order clock on subsequent reads.
                history["steps"].append(
                    dict(
                        op="ask",
                        id=ident,
                        query=c.query,
                        fields=[],
                        time=history["steps"][-1]["time"],
                    )
                )
    return plan, cases, corpus


def local_only():
    """Block any IP connection other than the local native embedding bridge."""
    original_connect, original_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def restrict(method):
        def guard(self, address):
            if address[0] not in ("127.0.0.1", "::1", "localhost"):
                raise RuntimeError("Network blocked during native lookup")
            return method(self, address)

        return guard

    socket.socket.connect = restrict(original_connect)
    socket.socket.connect_ex = restrict(original_connect_ex)


def modules():
    sys.path[:0] = [
        str(PUBLIC / "cognee"),
        str(PUBLIC.parents[1] / "chrono-product-261203"),
    ]
    from chrono_competitors import MEM, memory_instance
    from readback import LookupGateway, input_document, prior, search, verify_native_coverage

    return SimpleNamespace(
        memory_instance=memory_instance,
        LookupGateway=LookupGateway,
        MEM=MEM,
        input_document=input_document,
        prior=prior,
        search=search,
        verify_native_coverage=verify_native_coverage,
    )


def get_gluo(history, folder, cfg, encoder):
    result = []
    with chrono_gluo.GluoHistory(
        folder / "gluo.mind", cfg, encoder, None, history_id=history["id"]
    ) as memory:
        for step in history["steps"]:
            start = perf_counter()
            if step["op"] == "write":
                memory.apply(step)
            else:
                text = chrono_gluo.pack_evidence(memory.retrieve(step))
                result.append(
                    dict(
                        arm="gluo",
                        id=step["id"],
                        text=text,
                        status="ok",
                        latency_ms=(perf_counter() - start) * 1000,
                    )
                )
    return result


def get_mem0(history, folder, gateway, impl):
    name = history["id"]
    path = folder / "mem0"
    shutil.copytree(PUBLIC / "mem0" / name, path)
    os.environ["MEM0_DIR"] = str(path / "mem0-home")
    memory = impl.memory_instance(gateway, path)
    result = []
    try:
        for step in history["steps"]:
            if step["op"] != "ask":
                continue
            start = perf_counter()
            hits = memory.search(step["query"], filters={"user_id": name}, top_k=10)["results"]
            text = "\n".join(hit["memory"] for hit in hits).encode()[:4096].decode(errors="ignore")
            result.append(
                dict(
                    arm="mem0",
                    id=step["id"],
                    text=text,
                    status="ok",
                    latency_ms=(perf_counter() - start) * 1000,
                )
            )
    finally:
        close_mem0_memory(memory)
    return result


def get_cognee(history, folder, gateway, encoder, impl):
    name = history["id"]
    dataset = "history-" + name.lower().replace("_", "-")
    path = folder / "cognee"
    root = path / "native"
    original = PUBLIC / "cognee/cognee" / name / "native"
    expected = [impl.input_document(s) for s in history["steps"] if s["op"] == "write"]
    impl.verify_native_coverage(original, dataset=dataset, expected=expected, quiescent=True)
    shutil.copytree(original, root)
    settings = CogneeSettings(
        str(impl.prior.COG),
        root,
        dataset,
        gateway.url,
        "native-deepseek",
        gateway.key,
        gateway.url,
        encoder.fingerprint.model,
        384,
        gateway.key,
        chunk_size=254,
        timeout_seconds=120,
        request_timeout_seconds=90,
        native_llm_timeout_seconds=90,
    )
    impl.prior.OUT = path
    try:
        asyncio.run(impl.search(settings, history, path))
    except Exception:
        diagnostics = path / "native-diagnostics.json"
        if diagnostics.exists():
            shutil.copyfile(diagnostics, OUT / f"diagnostic-{name}.json")
        errors = Counter(r.get("error", "ok") for r in rows(path / "packets.jsonl"))
        print(name, "Cognee terminal", dict(errors), flush=True)
        raise
    return rows(path / "packets.jsonl")


def acquire_local(cases, corpus):
    local_only()
    impl = modules()
    os.environ.update(
        HF_HUB_CACHE=str(impl.prior.ADAPTERS / "tokenizer-cache"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        MEM0_TELEMETRY="False",
        FASTEMBED_CACHE_PATH=str(impl.MEM / "fastembed-cache"),
    )
    cfg, encoder, _ = chrono_gluo.build_runtime("none")
    cog_encoder = impl.prior.p.make_embedder(impl.prior.p.config())
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    if hasattr(encoder, "_load"):
        encoder._load()
    comparators = {
        arm: unified_public.load_native(arm, read_json(PUBLIC / "freeze.json")["cases"], False)
        for arm in ARMS
    }
    all_rows, audit = [], {}
    for history in corpus["histories"]:
        name = history["id"]
        with tempfile.TemporaryDirectory(dir=OUT) as temp:
            folder = Path(temp)
            if not any(step.get("id") in cases for step in history["steps"]):
                data = get_gluo(history, folder, cfg, encoder)
                exact = sum(r["text"] == comparators["gluo"][r["id"]]["text"] for r in data)
                audit[f"{name}/gluo"] = dict(exact=exact, original=len(data))
                continue
            gateway = impl.LookupGateway(
                None, cog_encoder, SimpleNamespace(out=folder, check=lambda: None), "local"
            )
            try:
                for arm, lookup in (
                    ("gluo", partial(get_gluo, history, folder, cfg, encoder)),
                    ("mem0", partial(get_mem0, history, folder, gateway, impl)),
                    ("cognee", partial(get_cognee, history, folder, gateway, cog_encoder, impl)),
                ):
                    data = lookup()
                    old = [r for r in data if r["id"] in comparators[arm]]
                    expected_ids = {
                        s["id"] for s in history["steps"] if s.get("id") in comparators[arm]
                    }
                    if {r["id"] for r in old} != expected_ids or any(
                        r["status"] != "ok" for r in data
                    ):
                        raise ValueError(
                            f"Failed native lookup or missing parity roster for {name}/{arm}"
                        )
                    exact = sum(r["text"] == comparators[arm][r["id"]]["text"] for r in old)
                    audit[f"{name}/{arm}"] = dict(exact=exact, original=len(old))
                    for row in data:
                        if row["id"] in cases:
                            all_rows.append(row | {"arm": arm})
                    print(name, arm, f"prior packets {exact}/{len(old)} exact", flush=True)
            finally:
                gateway.server.shutdown()
                gateway.server.server_close()
    campaign.write_json(OUT / "expanded-parity.json", audit)
    if any(r["exact"] != r["original"] for r in audit.values()):
        raise ValueError("Investigate historical packet parity before live comparison")
    if {(r["id"], r["arm"]) for r in all_rows} != {(ident, arm) for ident in cases for arm in ARMS}:
        raise ValueError("Missing native comparison packet")
    PRIVATE.write_text("".join(json.dumps(r) + "\n" for r in all_rows), encoding="utf-8")


def live(plan, cases):
    packets = rows(PRIVATE)
    if {(r["id"], r["arm"]) for r in packets} != {(ident, arm) for ident in cases for arm in ARMS}:
        raise ValueError("Frozen native packets missing")
    freeze = plan | {"packets": {f"{r['id']}/{r['arm']}": sha(r["text"]) for r in packets}}
    path = OUT / "expanded-packet-freeze.json"
    if path.exists() and read_json(path) != freeze:
        raise ValueError("Expanded native packet hashes changed after freeze")
    if not path.exists():
        campaign.write_json(path, freeze)
    socket.getaddrinfo("openrouter.ai", 443)
    ledger = open_ledger(sha(freeze), RUN, CAP)
    grader = build_grader(unified_public.ROOTS, judge_model=campaign.STUDENT)

    def send(url, body, key):
        if (
            url != ROUTE
            or body["model"] != campaign.STUDENT
            or body["provider"]["data_collection"] != "deny"
        ):
            raise ValueError("Unexpected model route")
        return metering.post_json(url, body, key)

    model = BoundedActionModel(
        role="student",
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        client=send,
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
    )

    def evaluate(r):
        ident, arm = r["id"], r["arm"]
        case = cases[ident]
        if len(r["text"].encode()) > 4096:
            raise ValueError("Native packet exceeds cap")
        request = ident + "/" + arm
        with metering.trace_scope(
            "scale-native-expanded.answer", case_id=case.id, candidate=request
        ):
            try:
                answer = model(messages(case, SEED.instructions, r["text"]), max_output_tokens=768)
            except ValueError as error:
                if "Incomplete student response" not in str(error):
                    raise
                return dict(id=ident, arm=arm, value=None, status="reader_failed")

        def judge(payload, *, max_output_tokens):
            with metering.trace_scope(
                "scale-native-expanded.grade", case_id=case.id, candidate=request
            ):
                return model(payload, max_output_tokens=max_output_tokens)

        grade = grader.score(case, answer, judge)
        return {k: grade[k] for k in ("value", "status", "metric", "protocol", "judge_calls")} | {
            "id": ident,
            "arm": arm,
            "answer_sha": sha(answer),
        }

    out = OUT / "expanded-grades.jsonl"
    known = {(r["id"], r["arm"]) for r in rows(out)}
    touched = {hashlib.sha256(f"{i}/{a}".encode()).hexdigest() for i, a in known}
    receipts = _meter_rows(campaign.DEFAULT_LEDGER, (RUN,))
    if any(r["candidate_hash"] not in touched or r["actual"] is None for r in receipts):
        raise ValueError("Pending or unmatched expanded receipts")
    pending = [r for r in packets if (r["id"], r["arm"]) not in known]
    random.Random(4456).shuffle(pending)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for offset in range(0, len(pending), 8):
            for result in pool.map(evaluate, pending[offset : offset + 8]):
                append(out, result)
            if offset % 40 == 0:
                print(f"Processed {min(offset + 8, len(pending))}/{len(pending)}", flush=True)


def report(cases):
    data = defaultdict(list)
    for r in rows(OUT / "expanded-grades.jsonl"):
        data[cases[r["id"]].dataset, r["arm"]].append(r)
    results = {
        f"{family}/{arm}": dict(
            requests=len(records),
            scored=sum(r["value"] is not None for r in records),
            utility=sum(r["value"] or 0 for r in records),
        )
        for (family, arm), records in data.items()
    }
    paired = {}
    for dataset in sorted({case.dataset for case in cases.values()}):
        for first, second in combinations(ARMS, 2):
            left = {r["id"]: r["value"] for r in data[dataset, first] if r["value"] is not None}
            right = {r["id"]: r["value"] for r in data[dataset, second] if r["value"] is not None}
            values = [left[i] - right[i] for i in left.keys() & right.keys()]
            paired[f"{dataset}/{first}/{second}"] = dict(
                paired=len(values),
                first_wins=sum(d > 0 for d in values),
                second_wins=sum(d < 0 for d in values),
                ties=sum(d == 0 for d in values),
                mean_delta=fmean(values) if values else None,
            )
    metered = _meter_rows(campaign.DEFAULT_LEDGER, (RUN,))
    packets = rows(PRIVATE)
    by_hash = {
        hashlib.sha256(f"{ident}/{arm}".encode()).hexdigest(): arm
        for ident in cases
        for arm in ARMS
    }
    systems = {}
    for arm in ARMS:
        fees = [row for row in metered if by_hash[row["candidate_hash"]] == arm]
        reads = [r for r in fees if r["stage"] == "scale-native-expanded.answer"]
        systems[arm] = dict(
            reader_p95_ms=p95([r["elapsed_ms"] for r in reads if r["elapsed_ms"] is not None]),
            reader_input_tokens=sum(r["prompt"] or 0 for r in reads),
            reader_output_tokens=sum(r["completion"] or 0 for r in reads),
            retrieval_p95_ms=p95([r["latency_ms"] for r in packets if r["arm"] == arm]),
            cost_microusd=sum(r["actual"] or 0 for r in fees),
        )
    campaign.write_json(
        OUT / "expanded-result.json",
        dict(
            results=results,
            systems=systems,
            paired=paired,
            usage={
                "spend_microusd": sum(r["actual"] or 0 for r in metered),
                "pending_microusd": sum(r["held"] for r in metered if r["actual"] is None),
                "receipts": sum(r["actual"] is not None for r in metered),
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "local", "live", "report"))
    args = parser.parse_args()
    frozen, samples, histories = roster()
    if args.mode == "local":
        acquire_local(samples, histories)
    elif args.mode == "live":
        live(frozen, samples)
    elif args.mode == "report":
        report(samples)
