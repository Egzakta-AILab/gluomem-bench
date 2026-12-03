"""Render the matched native utility measurements from the final receipts."""

import json
from pathlib import Path

import pypdfium2 as pdfium
from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib.colors import HexColor

ROOT = Path(__file__).resolve().parent
SYSTEMS = (
    ("gluo", "GluoMem", "#146e87"),
    ("mem0", "Mem0", "#a84f16"),
    ("cognee", "Cognee", "#67468c"),
)


def load(relative):
    return json.loads((ROOT / relative).read_bytes())


def render():
    public = load("public/analysis.json")["arms"]
    if any(public[arm]["scored_questions"] != 25 for arm, _, _ in SYSTEMS):
        raise ValueError("The comparison figure requires all 75 graded native public answers")
    actions = load("actions/value-audit.json")["systems"]
    neutral = load("neutral/value-audit.json")["systems"]
    labels = [
        ("Tool-action reader", "71 actions, 12 histories", actions),
        ("Neutral reader", "Same 71 actions", neutral),
        ("LoCoMo", "8 questions, 1 history", "locomo"),
        ("LongMemEval", "1 question, 1 history", "longmemeval_s_disjoint"),
        ("BEAM", "8 questions, history prefix", "beam_128k"),
        ("MemoryAgentBench", "8 questions, 1 history", "memoryagentbench"),
    ]
    width, height = 702, 496
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=HexColor("#ffffff"), strokeColor=None))

    def label(x, y, value, *, size=10, color="#212d34", bold=False, anchor="start"):
        drawing.add(
            String(
                x,
                y,
                value,
                fontName="Helvetica-Bold" if bold else "Helvetica",
                fontSize=size,
                fillColor=HexColor(color),
                textAnchor=anchor,
            )
        )

    label(22, 465, "Memory quality on matched requests", size=22, bold=True)
    label(22, 444, "Shared DeepSeek reader and 4 KiB of evidence per request", size=11)
    left, right, top = 183, 653, 388
    for idx, (_, name, color) in enumerate(SYSTEMS):
        x = 22 + idx * 100
        drawing.add(Circle(x + 4, 420, 3.5, fillColor=HexColor(color), strokeColor=None))
        label(x + 13, 417, name, bold=True)
    for p in range(0, 101, 25):
        x = left + (right - left) * p / 100
        drawing.add(Line(x, 85, x, top, strokeColor=HexColor("#dee6e9"), strokeWidth=0.65))
        label(x, top + 6, f"{p}%", size=9, anchor="middle", color="#506168")
    for idx, (name, scope, source) in enumerate(labels):
        y = 365 - idx * 52
        label(22, y, name, bold=True, size=11)
        label(22, y - 15, scope, size=9, color="#52626b")
        for offset, (arm, _, ink) in enumerate(SYSTEMS):
            score = (
                source[arm]["action"]["success"] / 71
                if isinstance(source, dict)
                else public[arm]["scores"]["datasets"][source]
            )
            x = left + (right - left) * score
            row = y + 7 - offset * 11
            drawing.add(Circle(x, row, 3, fillColor=HexColor(ink), strokeColor=None))
            label(x + 6, row - 3, f"{score * 100:.1f}".rstrip("0").rstrip("."), size=8, color=ink)
    label(
        22,
        51,
        "Tool rows show exact action success. Public rows show mean native task utility.",
        size=10,
    )
    label(
        22,
        33,
        "Empty memory passed the sole LongMemEval question. Each public family has one history.",
        size=10,
    )
    pdf = pdfium.PdfDocument(renderPDF.drawToString(drawing))
    page = pdf[0]
    page.render(scale=2).to_pil().save(ROOT / "comparison.png")
    page.close()
    pdf.close()


if __name__ == "__main__":
    render()
