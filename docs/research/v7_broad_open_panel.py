"""Outcome-blind answer diagnostics on existing conversation packet rows."""

import gzip
import json
from collections import defaultdict

from v7_broad_gate import digest, read
from v7_broad_histories import OUT, bake, cached, public


def main():
    questions = defaultdict(list)
    for fname in ("cached", "public"):
        for r in read(OUT / (fname + ".jsonl.gz")):
            if r["family"] in {"locomo_8", "qmsum_val", "longmemeval_s", "longmemeval_oracle"}:
                questions[r["family"]].append(r["id"])
    chosen = {
        (family, ident)
        for family, ids in questions.items()
        for ident in sorted(ids, key=lambda s: digest("v7broad-open/" + s))[:96]
    }
    refs = {}
    for h in json.loads(bake.LOCOMO_PATH.read_bytes()):
        for i, q in enumerate(h["qa"]):
            if "answer" in q:
                refs["locomo_8", f"{h['sample_id']}:{i}"] = str(q["answer"])
    for i, m in enumerate(read(bake.QMSUM_VAL_PATH)):
        for j, q in enumerate(m["specific_query_list"]):
            refs["qmsum_val", f"qm-val-{i:02d}:{j}"] = q["answer"]
    with gzip.open(OUT / "open-panel.jsonl.gz", "wt", encoding="utf8") as f:
        for source in (cached, public):
            for r in source(chosen):
                key = r["family"], r["id"]
                if key not in chosen:
                    continue
                if key in refs:
                    r["free_answer"] = refs[key]
                assert "free_answer" in r and "packets" in r
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
