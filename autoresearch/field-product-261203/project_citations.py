"""Project a previously acquired native shortlist through the product citation renderer."""

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from gluomem.context import cited_evidence
from gluomem.context.cited_evidence import EvidenceReference, render_cited_sources

HERE = Path(__file__).resolve().parent
_JSON_STRING = r'"(?:[^"\\]|\\.)*"'
_DISPLAY_TAIL = re.compile(
    rf"(?: \| speaker (?P<speaker>{_JSON_STRING}))?"
    rf" \| speaker role (?P<role>{_JSON_STRING})"
    rf" \| observed at (?P<observed>{_JSON_STRING})"
    rf" \| event date (?P<event>{_JSON_STRING})"
    rf" \| event date precision (?:day|month|year|unspecified) \| (?P<quote>{_JSON_STRING})"
)
_HISTORICAL = "Superseded historical evidence | "


@dataclass(frozen=True)
class DisplayedSource:
    event_id: str
    revision: int
    message_id: str | None
    participant_id: str | None
    message_role: str | None
    observed_at: str | None
    verbatim_span: str


def read_display(item, companion):
    text = item["text"]
    raw = item["raw"]
    if not item["verified"]:
        label, sep, displayed = text.partition(" | ")
        if not sep or not label.startswith("Stored ") or displayed != raw:
            raise ValueError("Stored frame receipt did not round-trip")
        return EvidenceReference(
            item["frame_id"], None, event_time=item["time"],
            stored_text=raw, stored_kind=label.removeprefix("Stored "),
        )
    historical = text.startswith(_HISTORICAL)
    text = text.removeprefix(_HISTORICAL)
    if not text.startswith("Source "):
        raise ValueError("Verified receipt is missing the source pointer")
    body = text.removeprefix("Source ")
    pointer, end = json.JSONDecoder().raw_decode(body)
    match = _DISPLAY_TAIL.fullmatch(body[end:])
    if match is None:
        raise ValueError("Verified receipt is missing source metadata")
    metadata = {k: json.loads(v) if v else None for k, v in match.groupdict().items()}
    if metadata["quote"] != raw:
        raise ValueError("Verified receipt quote did not round-trip")
    if companion is not None:
        if companion["raw"] != raw or companion["frame_id"] != item["frame_id"]:
            raise ValueError("Companion verified witness did not match")
        if companion["status"] in ("active", "superseded"):
            if historical != (companion["status"] == "superseded"):
                raise ValueError("Companion verified witness disagrees on frame status")
    source = DisplayedSource(
        *pointer, metadata["speaker"],
        None if metadata["role"] == "unknown" else metadata["role"],
        None if metadata["observed"] == "unknown" else metadata["observed"],
        raw,
    )
    event_time = None if metadata["event"] == "unknown" else metadata["event"]
    return EvidenceReference(item["frame_id"], source, event_time, historical)


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(item):
    return item["frame_id"], item["id"], item["raw"]


def replay(source_root, output, *, budget):
    native = source_root / "packets.jsonl"
    companion = source_root / "sources.jsonl"
    packets = jsonl(native)
    by_query = {row["id"]: row for row in jsonl(companion)}
    if len(packets) != len(by_query) or len(packets) != len({row["id"] for row in packets}):
        raise ValueError("Native and companion receipts do not have a one-to-one query roster")
    if set(by_query) != {row["id"] for row in packets}:
        raise ValueError("Native and companion query identities differ")
    output.mkdir(parents=True, exist_ok=True)
    projected = []
    counts = {"shortlist": 0, "projected": 0, "stored": 0, "historical": 0, "companion_matches": 0}
    for row in packets:
        if row["status"] != "ok":
            raise ValueError("Native acquisition must succeed before projection")
        witnesses = {key(item): item for item in by_query[row["id"]]["evidence"]}
        start = perf_counter()
        references = []
        for item in row["evidence"]:
            witness = witnesses.get(key(item))
            references.append(read_display(item, witness))
            counts["companion_matches"] += int(witness is not None)
        reconstruction_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        packet = render_cited_sources(references, max_bytes=budget)
        projection_ms = (perf_counter() - start) * 1000
        full = render_cited_sources(references)
        if list(full.references.values()) != references:
            raise ValueError("Projection changed native shortlist order")
        counts["shortlist"] += len(references)
        counts["projected"] += len(packet.references)
        counts["stored"] += sum(ref.source is None for ref in references)
        counts["historical"] += sum(ref.historical for ref in references)
        projected.append({
            "id": row["id"],
            "status": "ok",
            "text": packet.rendered,
            "references": {cite: asdict(ref) for cite, ref in packet.references.items()},
            "native_lookup_ms": row["latency_ms"],
            "reconstruction_ms": reconstruction_ms,
            "projection_ms": projection_ms,
            "latency_ms": row["latency_ms"] + projection_ms,
            "native_bytes": len(row["text"].encode("utf-8")),
            "projected_bytes": len(packet.rendered.encode("utf-8")),
            "full_projected_bytes": len(full.rendered.encode("utf-8")),
            "native_shortlist_size": len(references),
            "projected_size": len(packet.references),
        })
    with (output / "packets.jsonl").open("x", encoding="utf-8") as stream:
        for row in projected:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output / "manifest.json").write_text(
        json.dumps({
            "input_sha256": {path.name: sha256(path) for path in (native, companion)},
            "renderer_sha256": sha256(Path(cited_evidence.__file__)),
            "queries": len(projected),
            "budget_bytes": budget,
            "counts": counts,
            "calls": 0,
            "order": "Original query order and native evidence order; no retrieval or reranking.",
            "provenance": (
                "Reconstructed from the exact query-time native question receipts. "
                "Event IDs, revisions, message IDs, speaker, role, clocks and quotes "
                "were available in the stored display. Source references, offsets and "
                "scope were omitted in the old receipt and are not reconstructed. "
                "The companion verified witness receipt checks lifecycle when present."
            ),
            "timing": (
                "Native recorded lookup includes its original renderer. Projection "
                "and receipt reconstruction are measured independently."
            ),
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "source-first")
    parser.add_argument("--out", type=Path, default=HERE / "projection")
    parser.add_argument("--budget-bytes", type=int, default=1536)
    args = parser.parse_args()
    print(replay(args.source, args.out, budget=args.budget_bytes))


if __name__ == "__main__":
    main()
