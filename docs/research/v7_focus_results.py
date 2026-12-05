"""Validate paired public/reader receipts and summarize the frozen focused-recall trial."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from v7_focus import row_key


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return list(map(json.loads, f))


def groups(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def strata(rows, key, summarize):
    return {"all": summarize(rows), **{k: summarize(v) for k, v in groups(rows, key).items()}}


def paired_interval(rows, delta):
    # Keep all questions and language variants of an article together.
    samples = groups(rows, lambda r: r["article"]).values()
    totals = np.array([(sum(delta(r) for r in sample), len(sample)) for sample in samples])
    draws = np.random.default_rng(42).integers(0, len(totals), (5000, len(totals)))
    counts = totals[draws].sum(axis=1)
    return (100 * np.quantile(counts[:, 0] / counts[:, 1], [0.025, 0.975])).tolist()


def reader_rows(raw, arms, count):
    output = []
    for key, rows in groups(raw, row_key).items():
        assert len(rows) == len(arms) and {r["arm"] for r in rows} == arms
        assert len({r["gold"] for r in rows}) == 1
        record = dict(zip(("source", "query", "article", "q"), key, strict=True))
        for r in rows:
            record[r["arm"]] = {k: r[k] for k in ("correct", "input_tokens", "prediction")}
        record["gold"] = rows[0]["gold"]
        output.append(record)
    assert len(output) == count
    return output


def answers(rows):
    result = {"n": len(rows)}
    for arm in ("incumbent", "pack_only", "candidate"):
        result[arm] = {
            "correct": sum(r[arm]["correct"] for r in rows),
            "mean_tokens": float(np.mean([r[arm]["input_tokens"] for r in rows])),
        }
    for arm in ("incumbent", "pack_only"):
        result["ci_pp_vs_" + arm] = paired_interval(
            rows, lambda r, control=arm: r["candidate"]["correct"] - r[control]["correct"]
        )
    return result


def timing(rows):
    matched = [r for r in rows if "control_ms" in r]
    return {
        "n": len(rows),
        "parity": sum(r["parity"] for r in rows),
        "matched": len(matched),
        **{
            k: np.percentile([r[k] for r in matched], [50, 95]).tolist()
            for k in ("ms", "control_ms")
        },
        **{k: float(np.mean([r[k] for r in matched])) for k in ("tokens", "control_tokens")},
        "index_bytes": {r["source"]: r["blob_bytes"] for r in rows},
    }


def spans(rows):
    return {
        "n": len(rows),
        **{
            a: {k: sum(r[a][k] for r in rows) for k in ("top1", "span", "bytes")}
            for a in ("incumbent", "focus")
        },
        "span_delta_ci_pp": paired_interval(
            rows, lambda r: r["focus"]["span"] - r["incumbent"]["span"]
        ),
    }


def question_opening(question):
    match = re.match(
        r"(?:to |by |from |with |for )?(whom|whose|who|what|where|when|why|which|how)\b",
        question.strip(),
        re.IGNORECASE,
    )
    return match.group(1).lower() if match else "other"


def main(data, output):
    arms = {"incumbent", "candidate", "pack_only"}
    dev = reader_rows(read(data / "focus_dev.jsonl"), {"incumbent", "one", "two", "short"}, 768)
    held = reader_rows(read(data / "focus_eval.jsonl"), arms, 2160)
    assert len({r["article"] for r in held}) == 360
    assert not {r["article"] for r in held} & {r["article"] for r in dev}
    assert len({r["article"] for r in dev}) == 128
    public = read(data / "focus_public.jsonl.gz")
    live = read(data / "focus_live.jsonl.gz")
    xquad = read(data / "focus_xquad.jsonl.gz")
    assert len({(r["q"], r["query"]) for r in xquad}) == len(xquad) == 7140
    assert len({row_key(r) for r in live}) == len(live) == 192
    assert len({row_key(r) for r in public}) == len(public) == 5400
    native = {row_key(r): r for r in read(data / "verified_final.jsonl")}
    ranks = {row_key(r): r for r in read(data / "focus_ranks.jsonl.gz")}
    for r in public:
        key = row_key(r)
        r["incumbent_hit"] = native[key]["hit"]
        r["native_first"] = ranks[key]["ids"][0] == r["article"]
        r["shortlist_hit"] = r["article"] in ranks[key]["ids"]
    public_by_key = {row_key(r): r for r in public}
    for r in held:
        r["gold_in_focus"] = public_by_key[row_key(r)]["hit"]
    from v7_focus_xquad import dataset

    _, _, questions = dataset(data / "xquad.zip")
    for row in xquad:
        row["english_opening"] = question_opening(questions["en"][row["q"]])

    def direction(r):
        return r["query"] + " → " + r["source"]

    retrieval = strata(
        public,
        direction,
        lambda s: {
            k: sum(r[k] for r in s)
            for k in ("hit", "incumbent_hit", "native_first", "shortlist_hit")
        },
    )
    handoffs = read(data / "focus_handoffs.jsonl")
    imgs = read(data / "focus_images.jsonl.gz")
    assert len(handoffs) == 192 and len(imgs) == 1544
    summary = {
        "reader": strata(held, direction, answers),
        "retrieval": retrieval,
        "cached_sdk": timing(public),
        "live_sdk": timing(live),
        "xquad": strata(xquad, lambda r: r["query"], spans),
        "xquad_by_opening": strata(xquad, lambda r: r["english_opening"], spans),
        "reader_by_gold_source": {
            str(hit): {
                "n": len(rows),
                "candidate_correct": sum(r["candidate"]["correct"] for r in rows),
            }
            for hit, rows in groups(held, lambda r: r["gold_in_focus"]).items()
        },
        "reader_switched": {
            "gained": sum(
                r["candidate"]["correct"] and not r["incumbent"]["correct"] for r in held
            ),
            "lost": sum(r["incumbent"]["correct"] and not r["candidate"]["correct"] for r in held),
        },
        "guards": {
            "handoffs": sum(r["success"] for r in handoffs),
            "images": {
                k: sum(r[k] for r in imgs)
                for k in (
                    "correct",
                    "page_hit",
                    "resolved_correct",
                    "resolved_page",
                    "wrong_region",
                    "text_prior",
                    "oracle",
                )
            },
        },
    }
    (output / "results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with gzip.open(output / "receipts.jsonl.gz", "wt", encoding="utf-8") as f:
        for label, rows in (
            ("reader_dev", dev),
            ("reader_held", held),
            ("sdk", public),
            ("gpu", live),
            ("xquad", xquad),
        ):
            for r in rows:
                f.write(json.dumps(dict(dataset=label, **r), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.data, args.output)
