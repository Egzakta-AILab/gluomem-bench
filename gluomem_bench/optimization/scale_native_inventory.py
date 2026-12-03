"""Audit retained native stores and eligible original-question headroom locally."""

from . import campaign, unified_public
from .chrono_reader import read_json
from .scale_native_replay import ARCHIVE, ARMS, OUT


def audit():
    public = unified_public.OUT
    manifest = read_json(public / "freeze.json")
    groups = unified_public.source_groups(
        unified_public.build_panels(unified_public.ROOTS, unified_public.BENCH)[3]
    )
    old_ids = {(case["dataset"], case["example"]) for case in manifest["cases"].values()}
    entries = []
    for family in manifest["families"]:
        dataset, group = family["dataset"], family["group"]
        name = f"public-{dataset}"
        matching = [
            examples
            for examples in groups
            if examples[0].dataset == dataset
            and examples[0].group == group
            and any((c.dataset, c.id) in old_ids for c in examples)
        ]
        if len(matching) != 1:
            raise ValueError(f"Missing or ambiguous source group for {dataset}")
        counts = {c.id for c in matching[0]}
        mem0 = public / "mem0" / name / "qdrant" / "collection" / "mem0" / "storage.sqlite"
        cognee = public / "cognee" / "cognee" / name / "native"
        gluo = sorted(str(p.relative_to(public)) for p in public.rglob(f"{name}.mind"))
        entries.append(
            dict(
                dataset=dataset,
                group=group,
                original_questions=len(counts),
                previously_matched=family["questions"],
                possible_additional_if_all_stores_exist=max(0, len(counts) - family["questions"]),
                persisted_mem0_store=mem0.is_file(),
                persisted_cognee_native_root=cognee.is_dir(),
                retained_matching_gluomem_paths=gluo,
                source_units=family["source_units"],
                admitted_units=family["ingested_units"],
            )
        )
    locomo = {
        arm: (
            ARCHIVE / "native-comparison" / arm / "conv-47" / variant / "reader-evidence.jsonl"
        ).is_file()
        for arm, variant in ARMS.items()
    }
    campaign.write_json(
        OUT / "store-inventory.json",
        dict(
            native_public=entries,
            retained_conv47_packets=locomo,
            conv47_original_eligible_questions=150,
            conv47_already_matched_questions=150,
            require_local_gluomem_store_rebuild=True,
            reason="Unified GluoMem stores used a TemporaryDirectory and only persisted packets "
            "and write receipts. A local rebuild uses previously admitted data and no provider "
            "write calls. The older fully matched LoCoMo packets cover all eligible questions.",
        ),
    )


if __name__ == "__main__":
    audit()
