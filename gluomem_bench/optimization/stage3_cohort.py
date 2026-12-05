"""SHA-256 verified loader for the 4-family Stage-3 Sealed Holdout & Shootout cohort.

Families (302 total unseen questions across 4 distinct benchmarks):
  1. ``private_sealed``  (10 histories, 32 Qs — SHA f87a8add..., sealed before Stage 1)
  2. ``qmsum_val``       (12 stratified unseen meetings, 36 Qs — SHA fc7444e2...)
  3. ``personamem_held`` (15 stratified held personas, 36 Qs — SHA adf63c4f...)
  4. ``locomo_held``     (conv-44 48 Qs + conv-47 150 Qs = 198 Qs — SHA 79fa87e9...)
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

from gluomem_bench.optimization.late_interaction_bakeoff import (
    load_personamem_held,
    load_qmsum_val,
    sha256_file,
)
from gluomem_bench.optimization.stage1_retrieval_primitives import (
    extract_entities,
    extract_resolved_dates,
    parse_query_intent,
)
from gluomem_bench.optimization.stage2_live_locomo import load_held_locomo_data

ROOT = Path(__file__).resolve().parents[3]
PRIVATE_PATH = ROOT / "gluomem-bench/autoresearch/eval-v2-261204/sealed-holdout-private.json"
PRIVATE_SHA = "f87a8add1279dff8aa1bac44986df2c194a3a563653887b95db658f799289480"
PERSONA_DIR = ROOT / "tmp/personamem-v2-transfer"
QMSUM_VAL_PATH = ROOT / "tmp/qmsum-val-83d7768.jsonl"


def _anchor_date(text: str) -> date | None:
    if text.startswith("[") and len(text) >= 12 and text[11] == "]":
        try:
            return date.fromisoformat(text[1:11])
        except ValueError:
            return None
    return None


def _make_unit(
    uid: str,
    text: str,
    *,
    session_key: str,
    session_date: str = "",
    speaker: str = "",
    is_user: bool = False,
    withdrawn: bool = False,
) -> dict[str, Any]:
    resolved = extract_resolved_dates(text, _anchor_date(text))
    return {
        "uid": uid,
        "text": text,
        "dated_text": f"{text} {' '.join(resolved)}".strip() if resolved else text,
        "session_key": session_key,
        "session_date": session_date,
        "speaker": speaker,
        "is_user": is_user,
        "withdrawn": withdrawn,
        "resolved_dates": resolved,
        "entities": extract_entities(text),
        "size": len(text.encode("utf-8")) + 1,
    }


def load_stage3_cohort() -> list[dict[str, Any]]:
    """Return canonical list of histories across all 4 Stage-3 Sealed Holdout families."""
    cohort: list[dict[str, Any]] = []

    # 1. Private Sealed Holdout (SHA-256 verified)
    actual_sha = sha256_file(PRIVATE_PATH)
    if actual_sha != PRIVATE_SHA:
        raise ValueError(f"Sealed private holdout SHA mismatch: {actual_sha} != {PRIVATE_SHA}")
    priv = json.loads(PRIVATE_PATH.read_text(encoding="utf-8"))
    for h in priv["histories"]:
        hid = str(h["history_id"])
        units = []
        for t in h["turns"]:
            dt = str(t.get("date") or "")
            spk = str(t.get("speaker") or t.get("role") or "User")
            txt = f"[{dt}] {spk}: {t['text']}" if dt else f"{spk}: {t['text']}"
            units.append(
                _make_unit(
                    str(t["id"]),
                    txt,
                    session_key=f"{hid}:{dt or 's1'}",
                    session_date=dt,
                    speaker=spk,
                    is_user=(str(t.get("role", "")).lower() == "user"),
                    withdrawn=bool(t.get("withdrawn_before")),
                )
            )
        qs = []
        for q in h["questions"]:
            gold = str(q.get("gold") or "")
            if not gold and q.get("expected_json") is not None:
                gold = json.dumps(q["expected_json"], ensure_ascii=False)
            qs.append(
                {
                    "id": str(q["id"]),
                    "family": "private_sealed",
                    "subfamily": str(h["stratum"]),
                    "category": str(q.get("task") or h["stratum"]),
                    "question": str(q["query"]),
                    "answer": gold,
                    "forbidden_values": list(q.get("forbidden_values") or []),
                    "intent": parse_query_intent(str(q["query"])),
                }
            )
        cohort.append(
            {
                "history_id": hid,
                "family": "private_sealed",
                "subfamily": str(h["stratum"]),
                "units": units,
                "questions": qs,
            }
        )

    # 2. QMSum Unseen Validation Meetings (12 deterministic meetings, up to 3 Qs each = 36 Qs)
    qm_h, _ = load_qmsum_val()
    qm_raw_lines = [
        json.loads(line) for line in QMSUM_VAL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    qm_candidates = []
    for idx, m in enumerate(qm_raw_lines):
        gid = f"qm-val-{idx:02d}"
        if gid not in qm_h:
            continue
        spec_qs = [
            q for q in m.get("specific_query_list", []) if str(q.get("answer", "")).strip()
        ]
        if len(spec_qs) >= 3:
            qm_candidates.append((gid, spec_qs))
    qm_candidates.sort(key=lambda pair: hashlib.sha256(f"s3-qm:{pair[0]}".encode()).hexdigest())
    for gid, spec_qs in qm_candidates[:12]:
        raw_units = qm_h[gid]
        # Chunk meeting turns into ~12-turn topical sessions for batched sleep-time distillation
        units = [
            _make_unit(
                u.uid,
                u.text,
                session_key=f"{gid}:chunk{i // 25}",
                session_date="",
                speaker=u.text.split(":", 1)[0] if ":" in u.text else "Speaker",
                is_user=False,
            )
            for i, u in enumerate(raw_units)
        ]
        qs = [
            {
                "id": f"{gid}:q{qi}",
                "family": "qmsum_val",
                "subfamily": "meeting_specific",
                "category": "meeting_qa",
                "question": str(q["query"]),
                "answer": str(q["answer"]),
                "forbidden_values": [],
                "intent": parse_query_intent(str(q["query"])),
            }
            for qi, q in enumerate(spec_qs[:3])
        ]
        cohort.append(
            {
                "history_id": gid,
                "family": "qmsum_val",
                "subfamily": "meeting_specific",
                "units": units,
                "questions": qs,
            }
        )

    # 3. PersonaMem-v2 Held Personas (15 deterministic held personas, up to 3 Qs each -> 36 Qs)
    pm_h, pm_q = load_personamem_held()
    # Also load gold answers from benchmark.csv (correct_answer column)
    import csv

    pm_answers: dict[str, str] = {}
    with (PERSONA_DIR / "benchmark.csv").open(encoding="utf-8-sig", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            ans = str(row.get("correct_answer") or row.get("gold_answer") or "").strip()
            if not ans:
                # PersonaMem-v2 uses preference + answer options
                ans = str(row.get("preference") or "").strip()
            pm_answers[f"pm-{i}"] = ans

    pm_ids = sorted(
        [gid for gid in pm_h if len(pm_q.get(gid, [])) >= 2],
        key=lambda g: hashlib.sha256(f"s3-pm:{g}".encode()).hexdigest(),
    )
    pm_total = 0
    for gid in pm_ids:
        if pm_total >= 36:
            break
        raw_units = pm_h[gid]
        units = [
            _make_unit(
                u.uid,
                u.text,
                session_key=f"{gid}:s{i // 16}",
                session_date="",
                speaker="user" if u.is_user else "assistant",
                is_user=u.is_user,
            )
            for i, u in enumerate(raw_units)
        ]
        qs = []
        for q in pm_q[gid][:3]:
            ans = pm_answers.get(q["id"], "")
            if not ans:
                continue
            qs.append(
                {
                    "id": q["id"],
                    "family": "personamem_held",
                    "subfamily": str(q["task"]),
                    "category": str(q["task"]),
                    "question": str(q["query"]),
                    "answer": ans,
                    "forbidden_values": [],
                    "intent": parse_query_intent(str(q["query"])),
                }
            )
            pm_total += 1
            if pm_total >= 36:
                break
        if qs:
            cohort.append(
                {
                    "history_id": f"pm-{gid[:12]}",
                    "family": "personamem_held",
                    "subfamily": "personalization",
                    "units": units,
                    "questions": qs,
                }
            )

    # 4. Held-Out LoCoMo (conv-44 48 Qs + conv-47 150 Qs = 198 Qs)
    loc = load_held_locomo_data()
    for cid in ("conv-44", "conv-47"):
        item = loc[cid]
        units = [
            {
                **u,
                "is_user": False,
                "withdrawn": False,
            }
            for u in item["units"]
        ]
        qs = [
            {
                "id": q["id"],
                "family": "locomo_held",
                "subfamily": cid,
                "category": q["category"],
                "question": q["question"],
                "answer": q["answer"],
                "forbidden_values": [],
                "intent": parse_query_intent(q["question"]),
            }
            for q in item["questions"]
        ]
        cohort.append(
            {
                "history_id": cid,
                "family": "locomo_held",
                "subfamily": cid,
                "units": units,
                "questions": qs,
            }
        )

    return cohort


if __name__ == "__main__":
    c = load_stage3_cohort()
    by_fam: dict[str, tuple[int, int]] = {}
    for h in c:
        nh, nq = by_fam.get(h["family"], (0, 0))
        by_fam[h["family"]] = (nh + 1, nq + len(h["questions"]))
    print("Stage-3 Sealed Cohort:", by_fam, "Total Qs:", sum(v[1] for v in by_fam.values()))
