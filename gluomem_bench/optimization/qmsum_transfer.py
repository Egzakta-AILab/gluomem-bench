"""Local held-out QMSum retrieval on a pinned, independently sourced transcript split."""

import argparse
import hashlib
import json
import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import fmean
from time import perf_counter

from . import campaign, chrono_gluo, conversation_transfer as turn

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "gluomem-bench/autoresearch/transfer-261203/meetings"
PRIVATE = ROOT / "tmp/qmsum-transfer-local"
INPUT = ROOT / "tmp/qmsum-test-83d7768.jsonl"
SHA = "6bcd428211260ad2efae3af76cbaf6a7f5ae4bb5e1e59c45a4b8e89539cb9208"
COMMIT = "83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e"
BUDGET = 4096
PAGE = 2100
EPOCH = datetime(2025, 1, 1, tzinfo=UTC)
ARMS = ("native", "turn_unexpanded")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_hash(text):
    return digest(text.encode("utf-8"))


def load():
    if digest(INPUT.read_bytes()) != SHA:
        raise ValueError("QMSum input file differs from its pinned SHA256")
    return [json.loads(line) for line in INPUT.read_text(encoding="utf-8").splitlines() if line]


def transcript(meeting):
    return [f"{line['speaker']}: {line['content']}\n" for line in meeting["meeting_transcripts"]]


def roster(meetings):
    result = []
    for m, meeting in enumerate(meetings):
        turns = transcript(meeting)
        signature = text_hash("".join(turns))
        candidates = []
        for q, example in enumerate(meeting["specific_query_list"]):
            ranges = [(int(a), int(b)) for a, b in example["relevant_text_span"]]
            if not ranges:
                continue
            if any(not 0 <= a <= b < len(turns) for a, b in ranges):
                raise ValueError(f"Invalid span in meeting {m}, question {q}")
            rank = text_hash(f"qmsum-transfer-v1/{signature}/{q}/{example['query']}")
            candidates.append((rank, q, ranges))
        for rank, q, ranges in sorted(candidates)[:2]:
            example = meeting["specific_query_list"][q]
            result.append({
                "id": f"qmsum-m{m:02}-q{q:02}", "meeting": m, "question": q,
                "meeting_sha256": signature, "question_sha256": text_hash(example["query"]),
                "reference_sha256": text_hash(example["answer"]), "selection_rank": rank,
                "support_ranges": [list(pair) for pair in ranges],
            })
    return result


def freeze(meetings):
    selected = roster(meetings)
    manifest = {
        "source_commit": COMMIT, "input_sha256": SHA,
        "meetings": len(meetings),
        "specific_questions": sum(len(m["specific_query_list"]) for m in meetings),
        "selection": "Up to two lowest SHA256 ranks per meeting with valid annotated spans.",
        "packet_budget_bytes": BUDGET, "page_budget_bytes": PAGE,
        "arms": list(ARMS), "selected": selected,
        "evaluation_sha256": digest(Path(__file__).read_bytes()),
        "turn_index_sha256": digest(Path(turn.__file__).read_bytes()),
    }
    path = OUT / "freeze.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("QMSum freeze changed")
    else:
        campaign.write_json(path, manifest)
    return selected


def pages(lines):
    """Split at line or whitespace boundaries while preserving transcript bytes exactly."""
    output = []
    page = ""
    for line in lines:
        while line:
            if len((page + line).encode("utf-8")) <= PAGE:
                page += line
                break
            if page:
                output.append(page)
                page = ""
                continue
            prefix = line.encode("utf-8")[:PAGE].decode("utf-8", errors="ignore")
            cut = prefix.rfind(" ") + 1
            if cut < len(prefix) // 2:
                cut = len(prefix)
            output.append(line[:cut])
            line = line[cut:]
    if page:
        output.append(page)
    if "".join(output) != "".join(lines):
        raise ValueError("Transcript changed while paging")
    return output


def native_packet(memory, query, request_time):
    result = memory.client.recall(query, now_iso=request_time, include_sources=True)
    parts, seen, remaining = [], set(), BUDGET + 1
    for hit in result.hits:
        for source in hit.sources:
            raw = source.verbatim_span.rstrip("\n")
            size = len(raw.encode("utf-8")) + 1
            if raw and raw not in seen and size <= remaining:
                parts.append(raw)
                seen.add(raw)
                remaining -= size
    return "\n".join(parts)


def grams(text, n=5):
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
    return zip(*(words[i:] for i in range(n)))


def unique_grams(lines):
    """Map a phrase only when its normalized occurrence is unique in the meeting."""
    counts, locations = Counter(), {}
    for idx, line in enumerate(lines):
        for phrase in grams(line):
            locations[phrase] = idx
            counts[phrase] += 1
    return {phrase: locations[phrase] for phrase in counts if counts[phrase] == 1}


def evidence(packet, mapping, ranges):
    support = {idx for a, b in ranges for idx in range(a, b + 1)}
    unique = {phrase for line in packet.splitlines() for phrase in grams(line)}
    hit = {phrase for phrase in unique if phrase in mapping}
    hits = {phrase for phrase in hit if mapping[phrase] in support}
    available = {phrase for phrase, idx in mapping.items() if idx in support}
    hit_turns = {mapping[phrase] for phrase in hits}
    available_turns = {mapping[phrase] for phrase in available}
    span_hits = sum(any(a <= idx <= b for idx in hit_turns) for a, b in ranges)
    return {
        "packet_unique_5grams": len(unique),
        "mapped": len(hit),
        "support_5grams": len(hits),
        "outside_5grams": len(hit) - len(hits),
        "available_support_5grams": len(available),
        "support_turns_hit": len(hit_turns),
        "support_turns_with_unique_5grams": len(available_turns),
        "annotated_spans_hit": span_hits,
        "annotated_spans": len(ranges),
    }


def run_local(meetings, selected):
    cfg, embedder, extractors = chrono_gluo.build_runtime("none")
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    if hasattr(embedder, "_load"):
        embedder._load()
    by_meeting = defaultdict(list)
    for item in selected:
        by_meeting[item["meeting"]].append(item)
    metrics, local, builds = [], [], []
    with tempfile.TemporaryDirectory(dir=PRIVATE) as stores:
        for m, cases in sorted(by_meeting.items()):
            meeting = meetings[m]
            lines = transcript(meeting)
            docs = pages(lines)
            mapping = unique_grams(lines)
            start = perf_counter()
            index = turn.TurnIndex("".join(docs))
            turn_build_ms = (perf_counter() - start) * 1000
            hid = f"qmsum-m{m:02}"
            with chrono_gluo.GluoHistory(
                Path(stores) / (hid + ".mind"), cfg, embedder, extractors, history_id=hid
            ) as memory:
                start = perf_counter()
                for p, page in enumerate(docs):
                    memory.apply({
                        "op": "write", "source": f"p{p:04}", "text": page,
                        "time": (EPOCH + timedelta(minutes=p)).isoformat(),
                    })
                builds.append({
                    "meeting": m, "pages": len(docs), "turns": len(lines),
                    "bytes": sum(len(d.encode("utf-8")) for d in docs),
                    "native_build_ms": (perf_counter() - start) * 1000,
                    "turn_build_ms": turn_build_ms,
                })
                for item in cases:
                    query = meeting["specific_query_list"][item["question"]]["query"]
                    now = (EPOCH + timedelta(minutes=len(docs))).isoformat()
                    for arm in ARMS:
                        start = perf_counter()
                        packet = (
                            native_packet(memory, query, now) if arm == "native"
                            else index.packet(query, expand=False, max_bytes=BUDGET)
                        )
                        elapsed = 1000 * (perf_counter() - start)
                        size = len(packet.encode("utf-8"))
                        if size > BUDGET:
                            raise ValueError("Retrieved packet exceeds byte budget")
                        key = {"id": item["id"], "arm": arm}
                        metrics.append(key | {
                            "meeting": m, "packet_sha256": text_hash(packet), "bytes": size,
                            "lookup_ms": elapsed,
                        } | evidence(packet, mapping, item["support_ranges"]))
                        local.append(key | {"packet": packet})
            print(f"Completed meeting {m + 1}/{len(meetings)}", flush=True)
    campaign.write_json(PRIVATE / "packets.json", local)
    campaign.write_json(OUT / "builds.json", builds)
    campaign.write_json(OUT / "evidence.json", metrics)
    return metrics


def summarize(rows):
    def recall(row):
        return row["support_5grams"] / max(1, row["available_support_5grams"])

    def precision(row):
        return row["support_5grams"] / max(1, row["mapped"])

    summary = {}
    for arm in ARMS:
        cases = [row for row in rows if row["arm"] == arm]
        summary[arm] = {
            "cases": len(cases),
            "cases_with_support": sum(bool(r["support_5grams"]) for r in cases),
            "cases_with_all_spans": sum(
                r["annotated_spans_hit"] == r["annotated_spans"] for r in cases
            ),
            "mean_support_5gram_recall": fmean(map(recall, cases)),
            "mean_mapped_support_5gram_precision": fmean(map(precision, cases)),
            "mean_support_turn_recall": fmean(
                r["support_turns_hit"] / max(1, r["support_turns_with_unique_5grams"])
                for r in cases
            ),
            "mean_mapping_fraction": fmean(
                r["mapped"] / max(1, r["packet_unique_5grams"]) for r in cases
            ),
            "total_support_5grams": sum(r["support_5grams"] for r in cases),
            "total_outside_5grams": sum(r["outside_5grams"] for r in cases),
            "mean_bytes": fmean(r["bytes"] for r in cases),
            "lookup_p95_ms": sorted(r["lookup_ms"] for r in cases)[(95 * len(cases) + 99) // 100 - 1],
        }
    by_case = defaultdict(dict)
    for row in rows:
        by_case[row["id"]][row["arm"]] = row
    by_meeting = defaultdict(list)
    for pair in by_case.values():
        native, baseline = (pair[arm] for arm in ARMS)
        by_meeting[native["meeting"]].append(
            (recall(baseline) - recall(native), precision(baseline) - precision(native))
        )
    rng = random.Random(81221)
    intervals = [[] for _ in range(2)]
    for _ in range(4000):
        sample = rng.choices(sorted(by_meeting), k=len(by_meeting))
        for index in range(2):
            intervals[index].append(fmean(d[index] for m in sample for d in by_meeting[m]))
    summary["turn_minus_native_meeting_bootstrap_95"] = {
        name: [sorted(samples)[100], sorted(samples)[3899]]
        for name, samples in zip(("recall", "precision"), intervals, strict=True)
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "local"))
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True, parents=True)
    PRIVATE.mkdir(exist_ok=True, parents=True)
    meetings = load()
    selected = freeze(meetings)
    if stage == "local":
        rows = run_local(meetings, selected)
        campaign.write_json(OUT / "summary.json", summarize(rows))


if __name__ == "__main__":
    main()
