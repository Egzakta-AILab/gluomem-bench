"""Paired replay for the remaining conversation, authored, and field-action panels."""

import gzip
import json

from v7_broad_histories import OUT, ROOT, bake, pack, rank_lex


def history(family, group, units, questions):
    for q, order in zip(
        questions, rank_lex([t for _, t in units], [q["question"] for q in questions]), strict=True
    ):
        gold = set(q["evidence"])
        arms, packets = pack((units[i] for i in order), gold)
        row = dict(
            family=family,
            group=group,
            id=q["id"],
            task=q["task"],
            question=q["question"],
            support_count=len(gold),
            arms=arms,
        )
        yield row


def extra():
    histories, questions = bake.load_locomo_histories()
    for hid in ("conv-44", "conv-47"):
        yield from history(
            "locomo_remaining",
            hid,
            [(u.uid, u.text) for u in histories[hid]],
            [dict(q, question=q["query"]) for q in questions[hid]],
        )
    for mid, line in enumerate(
        (ROOT / "tmp/qmsum-test-83d7768.jsonl").read_text(encoding="utf8").splitlines()
    ):
        m = json.loads(line)
        gid = f"test-{mid}"
        units = [
            (j, t["speaker"] + ": " + t["content"]) for j, t in enumerate(m["meeting_transcripts"])
        ]
        qs = [
            dict(
                id=f"{gid}/{j}",
                task="specific",
                question=q["query"],
                evidence={
                    j for a, b in q.get("relevant_text_span", []) for j in range(int(a), int(b) + 1)
                },
            )
            for j, q in enumerate(m["specific_query_list"])
        ]
        yield from history("qmsum_test", gid, units, qs)
    bench = ROOT / "gluomem-bench"
    private = json.loads(
        (bench / "autoresearch/eval-v2-261204/sealed-holdout-private.json").read_bytes()
    )
    for h in private["histories"]:
        units = [(u["id"], u["text"]) for u in h["turns"] if not u.get("withdrawn_before")]
        qs = [
            dict(id=q["id"], task=q["task"], question=q["query"], evidence=q.get("evidence", []))
            for q in h["questions"]
        ]
        yield from history("private_v2", h["history_id"], units, qs)
    for suite in ("fixtures", "challenge"):
        from gluomem_bench.optimization.evaluation import _episode_cases, _issues

        path = bench / "gluomem_bench/optimization" / suite
        for split in ("train", "dev", "sealed"):
            gold = json.loads((path / f"{split}_expected.json").read_bytes())
            for h in json.loads((path / f"{split}_inputs.json").read_bytes()):
                gid = h["family"]
                for c in _episode_cases(dict(h, expected=gold[gid]), split):
                    units = [
                        (u.record_id, u.text) for u in c.input.sources if not _issues(c.input, u)
                    ]
                    gold_ids = {i for prop in c.expected.propositions for i in prop.source_ids}
                    q = dict(
                        id=f"{split}/{c.case_id}",
                        question=c.input.request,
                        task=c.kind,
                        evidence=gold_ids,
                    )
                    if units:
                        yield from history("optimizer_" + suite, gid, units, [q])
                    else:
                        arms, _ = pack([], gold_ids)
                        yield dict(
                            family="optimizer_" + suite,
                            group=gid,
                            id=q["id"],
                            task=c.kind,
                            question=c.input.request,
                            arms=arms,
                            support_count=len(gold_ids),
                        )
    from gluomem_bench.optimization.scale_fields import parse_evidence

    base = bench / "autoresearch/scale-261203"
    data = json.loads((base / "actions-holdout/holdout.json").read_bytes())
    requests = {s["id"]: s for h in data["histories"] for s in h["steps"] if "query" in s}
    gold = json.loads((base / "actions-holdout/holdout-gold.json").read_bytes())
    for ident, saved in json.loads((base / "fields/holdout/packets.json").read_bytes()).items():
        g = gold[ident]
        q = requests[ident]
        evidence_rows = parse_evidence(saved["base"]["control"])
        units = [(tuple(r["source"]), r["excerpt"]) for r in evidence_rows]
        evidence = set(g["witness_revisions"].items())
        arms, packets = pack(units, evidence)
        yield dict(
            family="field_actions",
            group=g["history"],
            id=ident,
            task=g["task"],
            question=q["query"],
            arms=arms,
            support_count=len(evidence),
            packets=packets,
            action_gold=g,
            field_request=q,
            field_sources=evidence_rows,
        )


if __name__ == "__main__":
    with gzip.open(OUT / "extra.jsonl.gz", "wt", encoding="utf8") as f:
        for r in extra():
            f.write(json.dumps(r) + "\n")
