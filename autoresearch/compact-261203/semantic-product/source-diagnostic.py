"""Cross-tabulate frozen SDK answers with official annotated transcript coverage."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from gluomem_bench.optimization import campaign, scale_native_bridge
from gluomem_bench.optimization.chrono_reader import read_json, sha
from gluomem_bench.optimization.multitask_data import _turn_units
from gluomem_bench.optimization.scaled_rank import _dated

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
ARMS = {"product_semantic_2048": 2048, "product_semantic_4096": 4096}
GROUPS = {"conv-44": 48, "conv-47": 150}
BUCKETS = ("complete", "partial", "none")


def normalize(text):
    return " ".join(text.split())


def evidence_ids(sample, turns, source_counts):
    """Reject impossible IDs and ambiguous rendered text before scoring coverage."""
    ids = tuple(dict.fromkeys(str(ident) for ident in sample.evidence))
    if not ids:
        return (), "missing_annotations"
    if any(len(turns[ident]) != 1 for ident in ids):
        return (), "unknown_or_ambiguous_turn_id"
    if any(source_counts[turns[ident][0]] != 1 for ident in ids):
        return (), "ambiguous_rendered_turn"
    return tuple(turns[ident][0] for ident in ids), None


def packet_boundaries(text):
    lines = [normalize(line) for line in text.splitlines()]
    lines = [line for line in lines if line]
    start = 0
    starts, ends = [], set()
    for line in lines:
        starts.append(start)
        start += len(line)
        ends.add(start)
        start += 1
    return " ".join(lines), starts, ends


def contains_turn(needle, packet):
    text, starts, ends = packet
    return any(index + len(needle) in ends and text.startswith(needle, index) for index in starts)


def indexed(records):
    selected = [row for row in records if row["group"] in GROUPS and row["arm"] in ARMS]
    by_key = {(row["group"], row["id"], row["arm"]): row for row in selected}
    if len(by_key) != len(selected):
        raise ValueError("Duplicate product semantic rows in the input")
    return by_key


def run(packet_path, scores_path):
    samples, histories, _, _, _ = scale_native_bridge.archive47()
    turn_index = {}
    for group in GROUPS:
        turns = defaultdict(list)
        counts = Counter()
        for unit in _dated(_turn_units(histories[group])):
            text = normalize(unit.text)
            turns[str(unit.id)].append(text)
            counts[text] += 1
        turn_index[group] = turns, counts

    packets = indexed(read_json(packet_path))
    scores = indexed(read_json(scores_path))
    if packets.keys() != scores.keys():
        raise ValueError("Product packet and settled score rosters differ")
    tables = {}
    classifications = []
    for group, expected in GROUPS.items():
        for arm, cap in ARMS.items():
            keys = [key for key in packets if key[0] == group and key[2] == arm]
            if len(keys) != expected:
                raise ValueError("Incomplete matched semantic diagnostic roster")
            cross = {bucket: {"correct": 0, "wrong": 0, "ungraded": 0} for bucket in BUCKETS}
            exclusions = Counter()
            excluded_scores = Counter()
            references, found = 0, 0
            for key in keys:
                _, ident, _ = key
                packet, answer = packets[key], scores[key]
                text = packet["text"]
                digest = sha(text)
                if (
                    len(text.encode()) != packet["bytes"]
                    or packet["bytes"] > cap
                    or digest != packet["packet_sha"]
                    or digest != answer["packet_sha"]
                ):
                    raise ValueError("Settled answer packet hash or byte cap does not match")
                value = answer["score"]
                if value not in (0, 1, None):
                    raise ValueError("Unexpected nonbinary LoCoMo grade")
                verdict = "ungraded" if value is None else ("correct" if value else "wrong")
                witnesses, reason = evidence_ids(samples[ident], *turn_index[group])
                if reason:
                    exclusions[reason] += 1
                    excluded_scores[verdict] += 1
                    continue
                visible = packet_boundaries(text)
                matched = sum(contains_turn(witness, visible) for witness in witnesses)
                references += len(witnesses)
                found += matched
                bucket = (
                    "complete" if matched == len(witnesses) else ("partial" if matched else "none")
                )
                cross[bucket][verdict] += 1
                classifications.append(
                    dict(
                        group=group,
                        id=ident,
                        arm=arm,
                        bucket=bucket,
                        verdict=verdict,
                        annotated_turns=len(witnesses),
                        matched_turns=matched,
                        packet_sha=digest,
                    )
                )
            tables[f"{group}/{arm}"] = dict(
                questions=expected,
                resolved_annotations=expected - sum(exclusions.values()),
                exclusions=exclusions,
                excluded_scores=excluded_scores,
                associated_annotated_turns=references,
                matched_annotated_turns=found,
                joint=cross,
            )
    campaign.write_json(
        OUT / "source-diagnostic.json",
        dict(
            packet_file_sha256=hashlib.sha256(packet_path.read_bytes()).hexdigest(),
            score_file_sha256=hashlib.sha256(scores_path.read_bytes()).hexdigest(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            official_dataset_sha256=scale_native_bridge.native.DATASET_HASH,
            method=(
                "Whitespace-normalized whole dated speaker turns aligned to packet line bounds. "
                "Partial means one or more but fewer than all intact annotated turns. "
                "Incomplete individual turns do not count as intact matches."
            ),
            tables=tables,
            classifications=classifications,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--packets", type=Path, default=ROOT / "tmp/compact-semantic-product/packets.json"
    )
    parser.add_argument("--scores", type=Path, default=OUT / "scores.json")
    args = parser.parse_args()
    run(args.packets, args.scores)
