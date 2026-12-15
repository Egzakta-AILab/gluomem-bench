"""Offline diagnostic for selection on untagged messages and screenshot-only dates."""

import hashlib
import io
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config import load_config
from gluomem.context.media import AssetRef, EvidenceLocator, interpret
from gluomem.storage.scope import MemoryScope

CASES = Path(__file__).with_name("m2_cases.txt")
CFG = load_config(
    overrides={
        "dspy.model": "mock",
        "components.allow_fake": True,
        "embedding.model": "mock",
        "write.extraction_backend": "fake",
        "write.source_first": True,
        "search.rerank.enabled": False,
        "models.mock.dim": 16,
        "storage.vector_dim": 16,
    }
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixture(i, line):
    project, goal, done, question = line.split("|")
    old, new = [
        ("Ivan", "Jelena"),
        ("Petar", "Milica"),
        ("Ana", "Vuk"),
        ("Nenad", "Marija"),
        ("Jovan", "Tea"),
    ][i % 5]
    lang = (i // 18 + 1) % 3
    meeting = ["Recipient is ", "Primalac je ", "Прималац је "][lang] + old
    correction = [
        "Ispravka, primalac je ",
        "Correction, recipient is ",
        "Correction, recipient is ",
    ][lang] + new
    return {
        "id": i,
        "project": project,
        "lang": ["en", "sr-Latn", "sr-Cyrl"][lang],
        "split": "dev" if i < 36 else "hidden",
        "owner": "analyst",
        "messages": {"a": meeting, "b": correction, "c": meeting, "d": done, "e": question},
        "projects": {project: ["b", "d", "e"], "peer": ["c"]},
        "next": goal,
        "pending": "q-" + str(i),
        "action": "draft_only",
        "date": f"2027-{1 + i // 27:02d}-{1 + i % 27:02d}",
        "gold": {
            "recipient": [new, "b", 2, "m1", len(correction) - len(new), len(correction)],
            "peer": [old, "c", 1, "m1", len(meeting) - len(old), len(meeting)],
            "date": ["screen", 1, [48, 64, 430, 128]],
        },
    }


def select(client, case):
    messages = case["messages"]
    for key, value in messages.items():
        client.ingest_event(
            event_id=key,
            revision=2 if key == "b" else 1,
            source_ref="receipt/" + key,
            messages=[{"message_id": "m1", "role": "user", "content": value}],
        )
    query = "recipient primalac прималац"

    def read(ids):
        return client.recall_dual_loop(query, only_event_ids=ids)

    def row(stage, ids):
        result = read(ids)
        return {
            "stage": stage,
            "bytes": result.bytes_used,
            "evidence": [
                [c.event_id, c.revision, c.message_id, c.span_start, c.span_end]
                for c in result.citations
            ],
            "packet": result.packet,
        }

    project = case["projects"][case["project"]]
    rows = [
        row("wide", None),
        row("selected", project),
        row("switch", ["c"]),
        row("revoked", []),
        row("partial", ["d", "e"]),
    ]
    client.retract_source("receipt/b")
    rows.append(row("withdrawn", project))
    return rows


def main(out):
    from PIL import Image
    from playwright.sync_api import sync_playwright
    from rapidocr_onnxruntime import RapidOCR

    out.mkdir(exist_ok=True)
    cases = [
        fixture(i, line) for i, line in enumerate(CASES.read_text(encoding="utf8").splitlines())
    ]
    assert len(cases) == len({c["project"] for c in cases}) == 54
    gold = json.dumps(cases, ensure_ascii=False, indent=2).encode()
    print("gold", digest(gold), "runner", digest(Path(__file__).read_bytes()), flush=True)
    (out / "gold.json").write_bytes(gold)
    ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 500, "height": 160})
        for case in cases:
            if case["split"] != "dev":
                continue
            i = case["id"]
            label = {"en": "Deadline", "sr-Latn": "Rok", "sr-Cyrl": "Рок"}[case["lang"]]
            page.set_content(
                f'<body style="font:24px Arial;margin:16px 48px">{label}'
                f'<div style="position:absolute;top:70px;font:40px Arial">{case["date"]}</div>'
            )
            raw = page.screenshot(path=out / f"{i}.png")
            asset = AssetRef("screen", 1, digest(raw), case["project"])
            loc = EvidenceLocator(asset, region=tuple(case["gold"]["date"][2]))

            def extract(data, locator):
                import numpy as np

                image = Image.open(io.BytesIO(data))
                values = {}
                for mode, frame in [("full", image), ("crop", image.crop(locator.region))]:
                    start = time.perf_counter()
                    lines, _ = ocr(np.array(frame))
                    found = re.findall(r"\d{4}-\d{2}-\d{2}", " ".join(r[1] for r in lines or []))
                    values[mode] = [found, round((time.perf_counter() - start) * 1000, 2)]
                return values

            scope = MemoryScope(principal_id=case["owner"])
            result = interpret(
                scope, case["project"], loc, lambda s, l: 1, lambda s, a: raw, extract
            )
            with EmbeddedMemoryClient.open(
                str(Path(tmp) / f"{i}.mind"), cfg=CFG, default_scope=scope
            ) as client:
                rows = select(client, case)
            receipt = {
                "id": i,
                "sha256": asset.sha256,
                "bytes": len(raw),
                "ocr": result,
                "rows": rows,
            }
            (out / f"{i}.json").write_text(json.dumps(receipt, ensure_ascii=False), encoding="utf8")
            print(i, result, [len(row["evidence"]) for row in rows], flush=True)
        browser.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
