"""Offline retrieval-only transfer check using PersonaMem-v2 publisher snippets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from gluomem_bench.optimization.campaign import write_json
from gluomem_bench.optimization.multitask_data import ContextUnit, MemorySample
from gluomem_bench.optimization.scaled_rank import BASE, BYTE_BUDGET, RankCache

REVISION = "dd8ebd2fbb2bbb099bba942e6adaba495232a86f"
INDEX = "benchmark/text/benchmark.csv"
INDEX_SHA = "adf63c4f5bceb51e4faa3ec496e41da04d2eda53eb8d8ccfb3ebf5178e4f26ca"
POLICIES_SHA = "8ff17203226004f2ab40cd99ffc95e6face63e04a858aba181e4de0bb8453468"
URL = f"https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2/resolve/{REVISION}"
ROSTER_SALT = "personamem-v2-transfer-v1"
_HISTORY = re.compile(r"data/chat_history_32k/chat_history_[0-9_]+_persona[0-9]+\.json")
_ARMS = ("base", "random", "gepa", "ada")


def _hash(value):
    return hashlib.sha256(value).hexdigest()


def _read(path, expected=None):
    raw = path.read_bytes()
    receipt = {"bytes": len(raw), "sha256": _hash(raw)}
    if expected is not None and receipt["sha256"] != expected:
        raise ValueError(f"Unexpected pinned content for {path.name}")
    return raw, receipt


def _selected(path, *, excluded=(), salt=ROSTER_SALT):
    _, receipt = _read(path, INDEX_SHA)
    by_persona = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for index, row in enumerate(csv.DictReader(source)):
            if (
                row["persona_id"] not in excluded
                and row["sensitive_info"] == "False"
                and row["chat_history_32k_link"]
            ):
                by_persona[row["persona_id"]].append((index, row))
    selected = []
    for persona in sorted(by_persona, key=lambda value: _hash(f"{salt}:{value}".encode())):
        selected.extend(by_persona[persona])
        if len(selected) >= 192:
            break
    return selected, receipt


def _roles(messages):
    return [(message["role"], message["content"]) for message in messages]


def _load(root, *, excluded=(), salt=ROSTER_SALT):
    selection, index_receipt = _selected(root / "benchmark.csv", excluded=excluded, salt=salt)
    histories = {}
    receipts = {INDEX: index_receipt}
    cases = []
    impossible = set()
    for index, row in selection:
        link = row["chat_history_32k_link"]
        if not _HISTORY.fullmatch(link):
            raise ValueError("Unexpected publisher history reference")
        if link not in histories:
            raw, receipts[link] = _read(root / Path(link).name)
            turns = _roles(json.loads(raw)["chat_history"])
            units = tuple(
                ContextUnit(str(position), text)
                for position, (role, text) in enumerate(turns)
                if role in {"user", "assistant"} and text.strip()
            )
            histories[link] = (turns, units)
        turns, units = histories[link]
        snippet = _roles(json.loads(row["related_conversation_snippet"]))
        starts = [
            start for start in range(len(turns)) if turns[start : start + len(snippet)] == snippet
        ]
        if not snippet or len(starts) != 1:
            raise ValueError(f"Publisher snippet is not uniquely aligned at benchmark row {index}")
        source = tuple(str(start) for start in range(starts[0], starts[0] + len(snippet)))
        if not set(source) <= {unit.id for unit in units}:
            raise ValueError(f"Publisher snippet falls outside the eligible turns at row {index}")
        question = row["user_query"]
        if ("user", question) in turns:
            raise ValueError(f"Current user request repeats verbatim in history at row {index}")
        if sum(len(text.encode("utf-8")) + 1 for _, text in snippet) > BYTE_BUDGET:
            impossible.add(str(index))
        cases.append(
            MemorySample(
                id=str(index),
                dataset="personamem_v2",
                task=row["conversation_scenario"],
                group=row["persona_id"],
                split="test",
                query=question,
                units=units,
                support_ids=source,
                support_kind="publisher_related_conversation_snippet",
            )
        )
    return cases, impossible, receipts


def _policies(path):
    raw, receipt = _read(path, POLICIES_SHA)
    freeze = json.loads(raw)
    policies = {method: freeze["rank_policies"][freeze["rank_aliases"][method]] for method in _ARMS}
    if policies["base"] != BASE:
        raise ValueError("Pinned campaign manifest lacks the expected BM25 control")
    return policies, receipt


def _score(cache, cases, policy):
    scores = []
    for case in cases:
        supporting = frozenset(case.support_ids)
        head = frozenset(cache.candidate_ids(case, policy, limit=20))
        packet = cache.packet(case, policy)
        if packet.bytes_used != len(packet.text.encode("utf-8")) or packet.bytes_used > BYTE_BUDGET:
            raise ValueError("Packet violated the fixed UTF-8 budget")
        packed = set(packet.ids)
        scores.append(
            {
                "any_at_20": int(bool(supporting & head)),
                "complete_at_20": int(supporting <= head),
                "any_in_packet": int(bool(supporting & packed)),
                "complete_in_packet": int(supporting <= packed),
                "packet_bytes": packet.bytes_used,
            }
        )
    return scores


def _summary(cases, scores, impossible, base):
    grouped = defaultdict(list)
    for case, score in zip(cases, scores, strict=True):
        grouped[case.group].append(score)
    return {
        "micro": {field: fmean(score[field] for score in scores) for field in scores[0]},
        "persona_macro": {
            field: fmean(fmean(score[field] for score in group) for group in grouped.values())
            for field in scores[0]
        },
        "complete_count": sum(score["complete_in_packet"] for score in scores),
        "complete_fraction_if_packable": fmean(
            score["complete_in_packet"]
            for case, score in zip(cases, scores, strict=True)
            if case.id not in impossible
        ),
        "complete_paired_vs_bm25": {
            "won": sum(
                score["complete_in_packet"] > other["complete_in_packet"]
                for score, other in zip(scores, base, strict=True)
            ),
            "lost": sum(
                score["complete_in_packet"] < other["complete_in_packet"]
                for score, other in zip(scores, base, strict=True)
            ),
        },
    }


def run(root, policy_path, out):
    policies, policy_receipt = _policies(policy_path)
    cases, impossible, receipts = _load(root)
    cache = RankCache(cases)
    results = {name: _score(cache, cases, policy) for name, policy in policies.items()}
    write_json(
        out,
        {
            "repository": "bowen-upenn/PersonaMem-v2",
            "revision": REVISION,
            "license": "CC-BY-4.0",
            "split": INDEX,
            "context": "publisher 32K conversations",
            "query_count": len(cases),
            "persona_count": len({case.group for case in cases}),
            "publisher_snippets_exactly_aligned": len(cases),
            "complete_snippet_cannot_fit_utf8_budget_count": len(impossible),
            "packet_byte_budget": BYTE_BUDGET,
            "roster_sha256": _hash(json.dumps([case.id for case in cases]).encode()),
            "benchmark_files": receipts,
            "frozen_campaign_manifest": policy_receipt,
            "policies": policies,
            "results": {
                name: _summary(cases, scores, impossible, results["base"])
                for name, scores in results.items()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--frozen-policies", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list-downloads", action="store_true")
    args = parser.parse_args()
    if args.list_downloads:
        selection, _ = _selected(args.data / "benchmark.csv")
        for name in sorted({row["chat_history_32k_link"] for _, row in selection}):
            print(f"{URL}/{name}")
    elif args.frozen_policies is None or args.out is None:
        parser.error("--frozen-policies and --out are required for the retrieval run")
    else:
        run(args.data, args.frozen_policies, args.out)
