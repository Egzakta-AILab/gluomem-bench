"""Run local overlap and deterministic lexical checks without transmitting text."""

import argparse
import re
import unicodedata
from collections import defaultdict

from . import campaign, decision_reader, qmsum_live as live, qmsum_transfer as qmsum
from .chrono_reader import sha


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def normalized(text):
    return " ".join(words(text))


def rouge_l(reference, candidate):
    """LCS F1 on NFKC casefolded word tokens, without stemming."""
    reference, candidate = words(reference), words(candidate)
    previous = [0] * (len(candidate) + 1)
    for token in reference:
        current = [0]
        for index, other in enumerate(candidate):
            current.append(
                previous[index] + 1 if token == other
                else max(previous[index + 1], current[index])
            )
        previous = current
    return 2 * previous[-1] / max(1, len(reference) + len(candidate))


def overlap(meetings, selected):
    from .multitask_data import load_multitask_data
    from .unified_public import ROOTS

    # These are the sampled loaders used in the previous four-family experiment.
    earlier = load_multitask_data(ROOTS, per_task=5000, beam_histories=20, prefer_support=False)
    queries = {
        qmsum.text_hash(normalized(meetings[row["meeting"]]["specific_query_list"][row["question"]]["query"]))
        for row in selected
    }
    transcripts = {
        qmsum.text_hash(normalized(value))
        for meeting in meetings
        for turn in meeting["meeting_transcripts"]
        for value in (turn["content"], turn["speaker"] + ": " + turn["content"])
        if len(words(value)) >= 12
    }
    by_family = defaultdict(lambda: {"questions": set(), "units": set(), "group_ids": set()})
    seen = set()
    for row in earlier.samples:
        stats = by_family[row.dataset]
        stats["questions"].add(qmsum.text_hash(normalized(row.query)))
        stats["group_ids"].add(row.group)
        key = row.dataset, id(row.units)
        if key in seen:
            continue
        seen.add(key)
        for unit in row.units:
            if len(words(unit.text)) >= 12:
                stats["units"].add(qmsum.text_hash(normalized(unit.text)))
    result = {}
    for family, values in sorted(by_family.items()):
        result[family] = {
            "earlier_unique_question_hashes": len(values["questions"]),
            "earlier_unique_unit_hashes_at_least_12_tokens": len(values["units"]),
            "earlier_groups": len(values["group_ids"]),
            "qmsum_question_hash_matches": len(values["questions"] & queries),
            "qmsum_turn_hash_matches": len(values["units"] & transcripts),
        }
    campaign.write_json(qmsum.OUT / "overlap.json", {
        "checks": "Exact normalized question or entire turn/source unit hashes.",
        "coverage": "Questions and source units accessible to the earlier four-family loader.",
        "qmsum_question_hashes": len(queries), "qmsum_turn_hashes": len(transcripts),
        "comparisons": result,
    })


def lexical(meetings, selected):
    packets = {
        (r["id"], r["arm"]): r["packet"]
        for r in decision_reader.read(qmsum.PRIVATE / "packets.json")
    }
    responses = {
        r["key"]: r
        for r in decision_reader.read_rows(qmsum.PRIVATE / "qmsum.reader-responses.jsonl")
    }
    scores = []
    for row in selected:
        ident = row["id"]
        example = meetings[row["meeting"]]["specific_query_list"][row["question"]]
        for arm in live.ARMS:
            packet = "" if arm == "empty" else packets[ident, arm]
            message = live.message(live.READER, {"question": example["query"], "excerpts": packet})
            reader = responses.get(sha([ident, message]), {})
            answer = reader.get("answer", "")
            score = rouge_l(example["answer"], answer) if reader.get("status") == "ok" else None
            scores.append({"id": ident, "meeting": row["meeting"], "arm": arm, "score": score})
    campaign.write_json(qmsum.OUT / "rouge-l.json", {
        "definition": "Non-stemmed normalized word LCS F1, independent of hosted judge.",
        "summary": live.summary(scores),
        "scores": scores,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("overlap", "rouge"))
    args = parser.parse_args()
    meetings = qmsum.load()
    selected = qmsum.freeze(meetings)
    (overlap if args.stage == "overlap" else lexical)(meetings, selected)


if __name__ == "__main__":
    main()
