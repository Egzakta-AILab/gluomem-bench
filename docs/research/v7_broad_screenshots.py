"""Supplementary V2 check on every locally pinned question image in both haystacks."""

import json
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean

from v7_broad_controls import LOCAL, PRIVATE, RUN, prefix, read, save, sha, v2_rows
from v7_broad_gate import digest
from v7_broad_gate import read as stream
from v7_broad_reader import free_score, generate
from v7_broad_results import normalized


def main():
    root = LOCAL / "trajectory/longmemeval-v2-data"
    checksums = root / "checksums.sha256"
    assert sha(checksums) == read(root.parent / "longmemeval-v2-pins.json")[checksums.name]
    expected = {
        path: checksum
        for checksum, path in (
            line.split(maxsplit=1) for line in checksums.read_text().splitlines()
        )
    }
    ocr = read(PRIVATE / "screenshot-ocr.json")
    for row in ocr:
        assert row["sha256"] == expected[row["image"]] == sha(root / row["image"])
    image_text = {row["image"]: row["text"] for row in ocr}
    questions = [json.loads(line) for line in (root / "questions.jsonl").read_bytes().splitlines()]
    refs = {q["id"]: q["image"] for q in questions if q["image"]}
    assert len(refs) == len(image_text) == 29 and set(refs.values()) == set(image_text)
    baseline = {
        r["id"]: r for r in stream(PRIVATE / "controls-packets-v2.jsonl.gz") if r["query_image"]
    }
    augmented = {r["id"]: r for r in v2_rows(screenshot_text=image_text)}
    assert len(baseline) == 58 and baseline.keys() == augmented.keys()

    def score(item):
        key, old = item
        augmented_row = augmented[key]
        record = dict(tier=old["tier"], case=digest(key))
        for name, row in (("text", old), ("ocr", augmented_row)):
            question = row["question"]
            if name == "ocr":
                question += "\nQuestion screenshot text:\n" + image_text[refs[row["question_id"]]]
            pieces = []
            room = 2048
            for witness in row["witnesses"]:
                if room <= 0:
                    break
                piece = prefix(witness["text"], room)
                if not piece:
                    break
                pieces.append(piece)
                room -= len(piece.encode("utf8")) + 1
            packet = "\n".join(pieces)
            answer, inp, out = generate(
                [
                    dict(
                        role="system",
                        content="Answer using the supplied evidence. Return only the answer.",
                    ),
                    dict(role="user", content=f"Evidence:\n{packet}\nQuestion:\n{question}"),
                ],
                96,
            )
            (reference,) = row["gold"]
            exact, f1 = free_score(answer, reference)
            record[name] = dict(
                reference_in_witness=any(normalized(reference) in normalized(t) for t in pieces)
                if reference
                else None,
                exact=exact,
                f1=f1,
                input=inp,
                output=out,
                leading_state=digest(row["witnesses"][0]["id"]),
            )
        return record

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(score, baseline.items()))
    summary = {}
    for tier in ("small", "medium"):
        rows = [r for r in results if r["tier"] == tier]
        summary[tier] = dict(
            n=len(rows),
            first_state_changed=sum(
                r["ocr"]["leading_state"] != r["text"]["leading_state"] for r in rows
            ),
        )
        for arm in ("text", "ocr"):
            summary[tier][arm] = dict(
                exact=sum(r[arm]["exact"] for r in rows),
                f1=fmean(r[arm]["f1"] for r in rows),
                input=fmean(r[arm]["input"] for r in rows),
                reference_in_witness=sum(
                    bool(r[arm]["reference_in_witness"])
                    for r in rows
                    if r[arm]["reference_in_witness"] is not None
                ),
            )
    save(
        RUN / "screenshots.json",
        dict(
            status="supplementary post-freeze diagnostic",
            engine="Windows OCR en-US",
            image_count=29,
            with_recognized_text=sum(bool(t.strip()) for t in image_text.values()),
            reader="local Qwen2.5-1.5B-Instruct Q4",
            summary=summary,
            rows=results,
        ),
    )


if __name__ == "__main__":
    main()
