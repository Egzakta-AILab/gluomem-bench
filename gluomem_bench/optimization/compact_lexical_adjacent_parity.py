"""Verify the public lexical SDK against its already paid exact packet inputs."""

import argparse
import tempfile
from pathlib import Path
from statistics import median

from gluomem.client import sdk as product_sdk
from gluomem.config.app_config import load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.llm import NullExtractors
from gluomem.search import semantic_transcript, transcript

from . import campaign, chrono_gluo, decision_reader
from . import compact_lexical_adjacent as benchmark
from . import compact_semantic_product_packets as source_driver
from . import scale_native_replay as native
from .chrono_reader import read_json, sha
from .turn_policy_trial import frozen


def verify(destination):
    place = benchmark.OUT
    if any((destination / name).exists() for name in ("sdk-parity.json", "sdk-parity-rows.json")):
        raise ValueError("Pass --out for a new receipt directory to preserve original measurements")
    original = read_json(place / "packet-freeze.json")
    authority = read_json(place / "dispatch.json")
    reference = read_json(benchmark.PRIVATE / "packets.json")
    if sha(reference) != original["packet_hash"] or sha(original) != authority["packet_freeze"]:
        raise ValueError("Reference packets or the paid grader dispatch changed")
    reference_by_case = {(r["id"], r["arm"]): r for r in reference}
    fixtures = source_driver.original_fixture()
    samples, read_sets, _ = fixtures.fixture()
    cfg = load_config(
        overrides={
            "write.source_first": True,
            "write.cognify.enabled": False,
            "write.extraction_backend": "none",
            "components.allow_fake": True,
            "dspy.model": "deepseek-flash",
        }
    )
    by_group, case_rows = {}, []
    with tempfile.TemporaryDirectory(dir=benchmark.PRIVATE) as work:
        for group, (writes, roster, _, scope) in read_sets.items():
            with chrono_gluo.GluoHistory(
                Path(work) / f"{group}.mind",
                cfg,
                MockEmbedder(),
                NullExtractors(),
                history_id=scope,
            ) as product:
                receipts, ingest_ms = source_driver.timed(fixtures.store_receipts, product, writes)
                if sha(receipts) != original["source_first"][group]["receipt_sha"]:
                    raise ValueError("Public SDK source-first receipts changed")
                ids = tuple(r["row_id"] for r in receipts)
                pages = source_driver.source_view(product, ids, writes)
                source = "".join(pages.values())
                call = product.client.recall_transcript
                kwargs = dict(
                    source_event_row_ids=ids,
                    scope=product.scope,
                    join_pages=True,
                    rank_adjacent=True,
                )
                first = samples[min(roster)].question
                _, cold_ms = source_driver.timed(call, first, max_bytes=2048, **kwargs)
                by_group[group] = dict(rebuild_source_ms=ingest_ms, first_read_ms=cold_ms, arms={})
                for ident in sorted(roster):
                    for arm, budget in benchmark.ARMS.items():
                        packet, ms = source_driver.timed(
                            call, samples[ident].question, max_bytes=budget, **kwargs
                        )
                        fixtures.assert_packet(packet, budget, pages, source)
                        expected = reference_by_case[ident, arm]
                        if packet != expected["text"] or sha(packet) != expected["packet_sha"]:
                            raise ValueError(
                                f"Public SDK output differs from paid packet {ident}/{arm}"
                            )
                        case_rows.append(
                            dict(
                                group=group,
                                id=ident,
                                arm=arm,
                                packet_sha=sha(packet),
                                bytes=len(packet.encode()),
                                lookup_ms=ms,
                            )
                        )
    found = {(r["id"], r["arm"]) for r in case_rows}
    if found != reference_by_case.keys() or len(case_rows) != len(reference_by_case):
        raise ValueError("Public SDK parity roster differs from the paid roster")
    for group, info in by_group.items():
        for arm in benchmark.ARMS:
            timings = [r["lookup_ms"] for r in case_rows if r["group"] == group and r["arm"] == arm]
            info["arms"][arm] = dict(
                exact=len(timings), p50_ms=median(timings), p95_ms=native.p95(timings)
            )
    source_hashes = {
        Path(module.__file__).name: decision_reader.digest_file(Path(module.__file__))
        for module in (product_sdk, transcript, semantic_transcript)
    }
    destination.mkdir(parents=True, exist_ok=True)
    campaign.write_json(destination / "sdk-parity-rows.json", case_rows)
    frozen(
        destination / "sdk-parity.json",
        {
            "role": (
                "offline public SDK receipt; original hosted grades and packets "
                "reused byte-for-byte"
            ),
            "source_hashes": source_hashes,
            "dispatch_sha": sha(authority),
            "reference_packet_hash": original["packet_hash"],
            "rows_sha": sha(case_rows),
            "exact_packets": len(case_rows),
            "groups": by_group,
            "new_provider_calls": 0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=benchmark.OUT)
    verify(parser.parse_args().out)
