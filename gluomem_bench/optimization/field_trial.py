"""Compare product writes and field-aware SDK retrieval on a frozen chronological trial."""

import argparse
from pathlib import Path

from .chrono_reader import rows, run_readers

DIRECTORY = Path(__file__).resolve().parents[2] / "autoresearch/field-product-261203"
RUN = "dec03-field-actions-schema-v1"
PACKETS = {
    "incumbent": "baseline/packets.jsonl",
    "incumbent_field": "baseline/field.jsonl",
    "source_first": "source-first/packets.jsonl",
    "combined": "source-first/field.jsonl",
    "combined_wide": "source-first/field-4k.jsonl",
    "mem0": "comparator/mem0.jsonl",
    "mem0_history": "comparator/mem0_history.jsonl",
}
ARMS = ("empty", *PACKETS)


def action_request(step):
    """All readers, including empty-memory, receive the same caller-supplied action schema."""
    return step["query"] + "\nJSON argument names: " + ", ".join(step["fields"]) + "."


def packets(questions):
    indexed = {
        ("empty", ident): {"text": "", "status": "ok", "latency_ms": 0, "id": ident}
        for ident in questions
    }
    for arm, path in PACKETS.items():
        for record in rows(DIRECTORY / path):
            ident = arm, record["id"]
            if record["id"] not in questions or ident in indexed:
                raise ValueError(f"Unexpected or duplicate packet {ident}")
            cap = 1536 if arm in {"incumbent_field", "combined"} else 4096
            if len(record["text"].encode()) > cap:
                raise ValueError(f"{arm} exceeded its registered packet budget")
            indexed[ident] = record
    return indexed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-minutes", type=int, default=0)
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument("--nominee", action="store_true")
    extra.add_argument("--projection", action="store_true")
    extra.add_argument("--projection-full", action="store_true")
    args = parser.parse_args()
    if args.nominee or args.projection or args.projection_full:
        if args.nominee:
            arm, name, byte_limit = "optimized", "nominee", 640
        elif args.projection_full:
            arm, name, byte_limit = "projection-4k", "projection-4k", 4096
        else:
            arm, name, byte_limit = "projection", "projection", 1536

        def extra_packets(questions):
            supplied = rows(DIRECTORY / arm / "packets.jsonl")
            if any(
                r["id"] not in questions or len(r["text"].encode()) > byte_limit
                for r in supplied
            ):
                raise ValueError(f"Invalid {arm} packets")
            indexed = {(arm, r["id"]): r for r in supplied}
            if len(indexed) != len(supplied):
                raise ValueError(f"Duplicate {arm} packet")
            return indexed

        run_readers(
            DIRECTORY,
            f"dec03-field-{name}-reader",
            1_500_000,
            (arm,),
            extra_packets,
            args.wait_minutes,
            query_for=action_request,
            result_dir=f"reader-{name}",
            reusable_trials=[
                DIRECTORY / "reader-with-schema/trials.jsonl",
                *([DIRECTORY / "reader-projection/trials.jsonl"] if args.projection_full else []),
            ],
        )
    else:
        run_readers(
            DIRECTORY,
            RUN,
            2_000_000,
            ARMS,
            packets,
            args.wait_minutes,
            query_for=action_request,
            result_dir="reader-with-schema",
        )
