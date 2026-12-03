from dataclasses import replace
from datetime import UTC, datetime

from gluomem_bench.optimization.multitask_data import ContextUnit, MemorySample
from gluomem_bench.optimization.scale_retrieval import BASE, prepare_history
from gluomem_bench.optimization.scale_retrieval_live import cluster_statistics


def test_policies_use_bounded_original_order_packets_without_supervision():
    now = datetime(2025, 1, 1, tzinfo=UTC)
    units = tuple(
        ContextUnit(
            str(i),
            f"Speaker: agenda item {i} Café {'é' * 310}",
            now,
            f"session-{i // 3}",
        )
        for i in range(16)
    )
    case = MemorySample("locomo", "single", "question", "history", "train", "agenda Café", units)
    secret = replace(case, gold="never visible", support_ids=("14",))
    _, first = next(prepare_history((case,)))
    _, second = next(prepare_history((secret,)))
    assert first.controls == second.controls
    policy = BASE | {"ranker": "hybrid", "pack": "coverage", "neighbors": 1, "diversity": 25}
    packet = first.packet(policy)
    assert packet == second.packet(policy)
    assert 0 < len(packet.encode("utf-8")) <= 4096
    indices = [int(line.split("item ")[1].split()[0]) for line in packet.splitlines()]
    assert indices == sorted(set(indices))


def test_cluster_primary_utility_weights_questions_by_source_history():
    records = [
        {"task": "recall", "group": "first", "delta": 1},
        {"task": "recall", "group": "first", "delta": 1},
        {"task": "recall", "group": "second", "delta": -1},
    ]
    report = cluster_statistics(records, draws=80)
    assert report["groups"] == 2
    assert report["delta"] == 0
    assert report["ci95"][0] < 0 < report["ci95"][1]
