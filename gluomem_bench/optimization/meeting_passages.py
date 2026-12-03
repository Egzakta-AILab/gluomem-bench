"""Compare continuous evidence blocks with isolated meeting turns at a fixed byte budget."""

import argparse
import hashlib
import json
import math
import random
import socket
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from statistics import fmean
from time import perf_counter

from dotenv import dotenv_values

from . import campaign, decision_reader, metering
from . import qmsum_live as live
from . import qmsum_transfer as meeting
from .action_transfer_resume import BoundedActionModel
from .chrono_reader import SECRET_PATH, open_ledger, sha
from .conversation_transfer import STOP, units
from .multitask_search import _BM25, _terms
from .qmsum_audit import rouge_l
from .turn_policy_trial import frozen

OUT = meeting.ROOT / "gluomem-bench/autoresearch/combine-261203/meetings"
PRIVATE = meeting.ROOT / "tmp/qmsum-passage-combination"
RUN = "dec03-combine-meeting-blocks-v1"
CAP = 350_000
BUDGET = 4096
ARMS = ("native", "turn_unexpanded", "passages")
SIZES = (512, 1024, 1536)
SHARES = (0, 0.25, 0.5)


class MeetingIndex:
    def __init__(self, lines, block_bytes):
        self.units = [u.text for u in units("".join(lines))]
        self.sizes = [len(u.encode()) + 1 for u in self.units]
        counts = [Counter(_terms(u)) for u in self.units]
        self.turns = _BM25(counts)
        self.blocks = []
        documents = []
        start = 0
        while start < len(counts):
            end, cost, terms = start, 0, Counter()
            while end < len(counts) and (end == start or cost + self.sizes[end] <= block_bytes):
                cost += self.sizes[end]
                terms.update(counts[end])
                end += 1
            self.blocks.append(range(start, end))
            documents.append(terms)
            start += max(1, (end - start) // 2)
        self.block_rank = _BM25(documents)

    def packet(self, query, sparse_share, budget=BUDGET):
        terms = set(_terms(query))
        query_terms = tuple(sorted(terms - STOP or terms))
        anchors = self.turns.rank(query_terms)
        chosen = set()
        used = 0

        def include(indices, limit):
            nonlocal used
            extra = set(indices) - chosen
            cost = sum(self.sizes[i] for i in extra)
            if used + cost <= limit + 1:
                chosen.update(extra)
                used += cost

        if sparse_share:
            for i, _ in anchors:
                include((i,), int(budget * sparse_share))
        for j, _ in self.block_rank.rank(query_terms):
            include(self.blocks[j], budget)
        for i, _ in anchors:
            include((i,), budget)
        result = "\n".join(self.units[i] for i in sorted(chosen))
        assert len(result.encode()) <= budget
        return result


def dataset():
    meetings = meeting.load()
    roster = meeting.freeze(meetings)
    order = sorted({r["meeting"] for r in roster}, key=lambda m: sha(["meeting-blocks-v1", m]))
    train = set(order[:12])
    return meetings, roster, train


def summarize(rows):
    recall = fmean(r["support_5grams"] / max(1, r["available_support_5grams"]) for r in rows)
    precision = fmean(r["support_5grams"] / max(1, r["mapped"]) for r in rows)
    return dict(
        questions=len(rows),
        recall=recall,
        precision=precision,
        harmonic=2 * recall * precision / (recall + precision) if recall + precision else 0,
        at_least_one=sum(r["annotated_spans_hit"] > 0 for r in rows),
        bytes=fmean(r["bytes"] for r in rows),
        lookup_p95_ms=sorted(r["lookup_ms"] for r in rows)[math.ceil(0.95 * len(rows)) - 1],
    )


def local():
    meetings, roster, train = dataset()
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    setting = {(size, share): f"block{size}_anchor{share}" for size in SIZES for share in SHARES}
    frozen(
        OUT / "protocol.json",
        dict(
            train=sorted(train),
            questions=70,
            budget=BUDGET,
            config=list(setting.values()),
            objective="Maximize harmonic mean of precision and recall on 12 development meetings.",
            model=campaign.STUDENT,
            code=decision_reader.digest_file(Path(__file__)),
            cap_micros=CAP,
        ),
    )
    baselines = decision_reader.read(meeting.OUT / "evidence.json")
    for phase in ("development", "evaluation"):
        rows = [r for r in baselines if (r["meeting"] in train) == (phase == "development")]
        settings = (
            setting
            if phase == "development"
            else {
                k: v
                for k, v in setting.items()
                if v == decision_reader.read(OUT / "selection.json")["winner"]
            }
        )
        packets = {}
        for m, transcript in enumerate(meetings):
            if (m in train) != (phase == "development"):
                continue
            lines = meeting.transcript(transcript)
            mapping = meeting.unique_grams(lines)
            indexes = {size: MeetingIndex(lines, size) for size in sorted({s for s, _ in settings})}
            for case in (c for c in roster if c["meeting"] == m):
                query = transcript["specific_query_list"][case["question"]]["query"]
                for (size, share), arm in settings.items():
                    start = perf_counter()
                    packet = indexes[size].packet(query, share)
                    lookup = (perf_counter() - start) * 1000
                    rows.append(
                        dict(
                            id=case["id"],
                            meeting=m,
                            arm=arm,
                            bytes=len(packet.encode()),
                            lookup_ms=lookup,
                            packet_sha256=meeting.text_hash(packet),
                            **meeting.evidence(packet, mapping, case["support_ranges"]),
                        )
                    )
                    if phase == "evaluation":
                        packets[case["id"]] = packet
        scores = {
            arm: summarize([r for r in rows if r["arm"] == arm])
            for arm in sorted({r["arm"] for r in rows})
        }
        campaign.write_json(OUT / f"{phase}.json", dict(scores=scores, rows=rows))
        if phase == "development":
            winner = min(settings.values(), key=lambda arm: (-scores[arm]["harmonic"], arm))
            frozen(OUT / "selection.json", dict(winner=winner))
        else:
            frozen(PRIVATE / "packets.json", packets)
        print(phase, {arm: round(s["harmonic"], 3) for arm, s in scores.items()})


def execute(jobs, stage, limit, ledger, model):
    path = PRIVATE / (stage + ".jsonl")
    cache = {r["key"]: r for r in decision_reader.read_rows(path)} if path.exists() else {}
    with closing(ledger.connect()) as db:
        registered = db.execute(
            "SELECT candidate_hash,status FROM optimization_usage WHERE run=? AND stage=?",
            (RUN, stage),
        ).fetchall()
    if {hashlib.sha256(k.encode()).hexdigest() for k in cache} != {
        k for k, s in registered if s == "received"
    } or any(s != "received" for _, s in registered):
        raise RuntimeError("Reconcile unfinished dispatch before resuming")
    if not cache.keys() <= jobs.keys():
        raise ValueError("Cached job outside frozen roster")

    def call(key):
        ident, messages = jobs[key]
        with metering.trace_scope(stage, case_id=ident, candidate=key):
            try:
                return dict(key=key, answer=model(messages, max_output_tokens=limit), status="ok")
            except ValueError as e:
                if not str(e).startswith("Incomplete student response; usage charged"):
                    raise
                return dict(key=key, answer="", status="incomplete")

    todo = sorted(jobs.keys() - cache.keys())
    random.Random(1632).shuffle(todo)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0, len(todo), 4):
            futures = [pool.submit(call, key) for key in todo[i : i + 4]]
            errors = []
            for f in futures:
                try:
                    row = f.result()
                except Exception as e:
                    errors.append(e)
                    continue
                decision_reader.append(path, row)
                cache[row["key"]] = row
            if errors:
                raise errors[0]
    return cache


def paired(rows, arm, metric, all_cases):
    groups = defaultdict(list)
    for r in rows:
        a, b = r["passages"][metric], r[arm][metric]
        if all_cases or (a is not None and b is not None):
            groups[r["meeting"]].append((a or 0) - (b or 0))
    ids = sorted(groups)
    if not ids:
        return None
    rng = random.Random(173)
    boot = sorted(
        fmean(d for k in rng.choices(ids, k=len(ids)) for d in groups[k]) for _ in range(4000)
    )
    return dict(
        n=sum(map(len, groups.values())),
        delta=fmean(d for g in groups.values() for d in g),
        interval=[boot[100], boot[3899]],
    )


def hosted():
    meetings, roster, train = dataset()
    selected = [r for r in roster if r["meeting"] not in train]
    packets = decision_reader.read(PRIVATE / "packets.json")
    expected = {
        r["id"]: r["packet_sha256"]
        for r in decision_reader.read(OUT / "evaluation.json")["rows"]
        if r["arm"] == decision_reader.read(OUT / "selection.json")["winner"]
    }
    if {k: meeting.text_hash(v) for k, v in packets.items()} != expected or len(selected) != 46:
        raise ValueError("Unexpected meeting packets or evaluation roster")
    old = {
        (r["id"], r["arm"]): r["packet"]
        for r in decision_reader.read(meeting.PRIVATE / "packets.json")
    }
    archive = {
        r["key"]: r
        for r in decision_reader.read_rows(meeting.PRIVATE / "qmsum.reader-responses.jsonl")
    }
    jobs, refs, outputs = {}, {}, {}
    for row in selected:
        ident = row["id"]
        ref = meetings[row["meeting"]]["specific_query_list"][row["question"]]
        refs[ident] = ref
        for arm in ARMS:
            packet = packets[ident] if arm == "passages" else old[ident, arm]
            if len(packet.encode()) > BUDGET:
                raise ValueError("Packet exceeds permitted byte limit")
            msg = live.message(live.READER, {"question": ref["query"], "excerpts": packet})
            key = sha([ident, msg])
            if key in archive:
                outputs[ident, arm] = archive[key]
            elif arm == "passages":
                jobs[key] = (ident, msg)
            else:
                raise ValueError("Missing archived baseline reader receipt")
    manifest = dict(
        protocol=decision_reader.digest_file(OUT / "protocol.json"),
        selected=decision_reader.read(OUT / "selection.json"),
        reader_requests=sha(jobs),
        questions=len(selected),
    )
    frozen(OUT / "live-freeze.json", manifest)
    socket.getaddrinfo("openrouter.ai", 443)
    ledger = open_ledger(sha(manifest), RUN, CAP)
    model = BoundedActionModel(
        role="student",
        model=campaign.STUDENT,
        rates=campaign.STUDENT_RATES,
        ledger=ledger,
        key=dotenv_values(SECRET_PATH, interpolate=False)["OPENROUTER_API_KEY"],
        client=live.gated_transport,
    )
    answers = execute(jobs, "combine.meeting.read", live.READER_TOKENS, ledger, model)
    for key, (ident, _) in jobs.items():
        outputs[ident, "passages"] = answers[key]
    judges, assignments = {}, {}
    for row in selected:
        ident = row["id"]
        order = list(ARMS)
        random.Random(sha(["blind-labels", ident])).shuffle(order)
        labels = {
            label: arm
            for label, arm in zip("ABC", order, strict=True)
            if outputs[ident, arm]["status"] == "ok"
        }
        msg = live.message(
            live.JUDGE,
            dict(
                question=refs[ident]["query"],
                reference=refs[ident]["answer"],
                candidates={k: outputs[ident, v]["answer"] for k, v in labels.items()},
            ),
        )
        key = sha([ident, msg])
        if labels:
            judges[key] = (ident, msg)
        assignments[ident] = key, labels
    frozen(OUT / "judge-freeze.json", dict(digest=sha(judges), count=len(judges)))
    judgments = execute(judges, "combine.meeting.grade", live.JUDGE_TOKENS, ledger, model)
    rows = []
    for r in selected:
        ident = r["id"]
        key, labels = assignments[ident]
        try:
            grades = json.loads(judgments.get(key, {}).get("answer", ""))
        except ValueError:
            grades = {}
        valid = (
            isinstance(grades, dict)
            and grades.keys() == labels.keys()
            and all(type(v) is int and 0 <= v <= 4 for v in grades.values())
        )
        values = {labels[k]: v for k, v in grades.items()} if valid else {}
        record = dict(id=ident, meeting=r["meeting"])
        for arm in ARMS:
            result = outputs[ident, arm]
            record[arm] = dict(
                grade=values.get(arm),
                rouge=rouge_l(refs[ident]["answer"], result["answer"])
                if result["status"] == "ok"
                else None,
            )
        rows.append(record)
    report = {
        arm: dict(
            mean_zero=fmean((r[arm]["grade"] or 0) for r in rows),
            graded=sum(r[arm]["grade"] is not None for r in rows),
        )
        for arm in ARMS
    }
    contrasts = {
        a: {
            m: {p: paired(rows, a, m, p == "missing_zero") for p in ("complete", "missing_zero")}
            for m in ("grade", "rouge")
        }
        for a in ARMS[:2]
    }
    campaign.write_json(
        OUT / "live-results.json", dict(arms=report, contrasts=contrasts, rows=rows)
    )
    campaign.write_json(OUT / "usage.json", campaign.budget_report(campaign.DEFAULT_LEDGER, RUN))
    print(report, contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("local", "hosted"))
    (local if parser.parse_args().stage == "local" else hosted)()
