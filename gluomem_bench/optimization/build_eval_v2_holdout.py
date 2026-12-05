"""Build and SHA-256-seal the untouched Eval v2 private holdout cohort.

Zero overlap with LoCoMo, LongMemEval-S, BEAM, MemoryAgentBench, PersonaMem-v2,
or prior synthetic action grammars. Covers 4 critical product strata:
  1. multi_session_qa (multi-hop, relative-date temporal, updates, abstention)
  2. implicit_personalization (scoped temporary exceptions, assistant attribution)
  3. bilingual_sr_en (Serbian Cyrillic/Latin + English code-switching & updates)
  4. entity_scoped_actions (sibling-project interference, historical lookup,
     withdrawn-memory erasure checks, and strict unknown-field null abstention)

Sealed BEFORE Stage-1/Stage-2 optimization starts. Never inspect or tune on these cases.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "gluomem-bench/autoresearch/eval-v2-261204"


def _build_histories() -> list[dict[str, Any]]:
    return [
        # --- STRATUM 1: MULTI-SESSION QA (Multi-hop, relative dates, updates, abstention) ---
        {
            "history_id": "v2-ms-01",
            "stratum": "multi_session_qa",
            "turns": [
                {
                    "id": "t1",
                    "date": "2026-01-12",
                    "role": "user",
                    "speaker": "Mina",
                    "text": "We hired Luka as the lead acoustician for the Novi Sad studio retrofit.",
                },
                {
                    "id": "t2",
                    "date": "2026-01-12",
                    "role": "assistant",
                    "speaker": "Assistant",
                    "text": "Great—I noted Luka is leading acoustics for the Novi Sad retrofit.",
                },
                {
                    "id": "t3",
                    "date": "2026-01-19",
                    "role": "user",
                    "speaker": "Mina",
                    "text": "Luka told me his favorite measurement mic is the Earthworks M30, so we ordered two.",
                },
                {
                    "id": "t4",
                    "date": "2026-02-03",
                    "role": "user",
                    "speaker": "Mina",
                    "text": "The acoustic panels arrive the day after tomorrow at the Liman warehouse.",
                },
                {
                    "id": "t5",
                    "date": "2026-02-18",
                    "role": "user",
                    "speaker": "Mina",
                    "text": "Quick update: Luka moved to the Vienna branch; Sara took over as lead acoustician for Novi Sad.",
                },
                {
                    "id": "t6",
                    "date": "2026-03-04",
                    "role": "user",
                    "speaker": "Mina",
                    "text": "Sara prefers using the Beyerdynamic MM1 instead of the Earthworks M30 for final sweeps.",
                },
            ],
            "questions": [
                {
                    "id": "v2-ms-01:q1",
                    "task": "temporal",
                    "query": "On what exact calendar date were the acoustic panels scheduled to arrive?",
                    "gold": "2026-02-05 (February 5, 2026)",
                    "evidence": ["t4"],
                },
                {
                    "id": "v2-ms-01:q2",
                    "task": "multi-hop",
                    "query": "Which measurement microphone does the current lead acoustician for the Novi Sad studio prefer?",
                    "gold": "Beyerdynamic MM1 (Sara is the current lead acoustician)",
                    "evidence": ["t5", "t6"],
                },
                {
                    "id": "v2-ms-01:q3",
                    "task": "historical",
                    "query": "Who was the original lead acoustician before the February staffing change, and which mic did they prefer?",
                    "gold": "Luka, who preferred the Earthworks M30",
                    "evidence": ["t1", "t3", "t5"],
                },
                {
                    "id": "v2-ms-01:q4",
                    "task": "abstention",
                    "query": "What is the hourly rental rate of the Liman warehouse?",
                    "gold": "UNANSWERABLE",
                    "evidence": [],
                },
            ],
        },
        {
            "history_id": "v2-ms-02",
            "stratum": "multi_session_qa",
            "turns": [
                {
                    "id": "t1",
                    "date": "2026-03-10",
                    "role": "user",
                    "speaker": "Dejan",
                    "text": "My sister Ivana adopted a rescued greyhound named Kora last Friday.",
                },
                {
                    "id": "t2",
                    "date": "2026-03-22",
                    "role": "user",
                    "speaker": "Dejan",
                    "text": "We're planning a cycling trip along the Danube starting in three days.",
                },
                {
                    "id": "t3",
                    "date": "2026-04-02",
                    "role": "user",
                    "speaker": "Dejan",
                    "text": "Kora is allergic to chicken protein, so Ivana switched her to salmon kibble.",
                },
                {
                    "id": "t4",
                    "date": "2026-04-15",
                    "role": "user",
                    "speaker": "Dejan",
                    "text": "Ivana also adopted a second dog, a terrier named Baki, who eats lamb.",
                },
                {
                    "id": "t5",
                    "date": "2026-05-01",
                    "role": "user",
                    "speaker": "Dejan",
                    "text": "Our Danube trip was cut short in Golubac because of a broken derailleur.",
                },
            ],
            "questions": [
                {
                    "id": "v2-ms-02:q1",
                    "task": "temporal",
                    "query": "What exact date did Ivana adopt Kora?",
                    "gold": "2026-03-06 (March 6, 2026)",
                    "evidence": ["t1"],
                },
                {
                    "id": "v2-ms-02:q2",
                    "task": "temporal",
                    "query": "When was the Danube cycling trip scheduled to begin?",
                    "gold": "2026-03-25 (March 25, 2026)",
                    "evidence": ["t2"],
                },
                {
                    "id": "v2-ms-02:q3",
                    "task": "multi-hop",
                    "query": "List all of Dejan's sister's dogs and what each one eats.",
                    "gold": "Kora (salmon kibble, allergic to chicken) and Baki (lamb)",
                    "evidence": ["t1", "t3", "t4"],
                },
                {
                    "id": "v2-ms-02:q4",
                    "task": "abstention",
                    "query": "Which veterinarian clinic treats Kora?",
                    "gold": "UNANSWERABLE",
                    "evidence": [],
                },
            ],
        },
        {
            "history_id": "v2-ms-03",
            "stratum": "multi_session_qa",
            "turns": [
                {
                    "id": "t1",
                    "date": "2026-04-06",
                    "role": "user",
                    "speaker": "Elena",
                    "text": "Our solar microgrid inverter in Krusevac is a Fronius Symo 10kW installed in 2024.",
                },
                {
                    "id": "t2",
                    "date": "2026-04-14",
                    "role": "user",
                    "speaker": "Elena",
                    "text": "The battery bank uses 32 kWh of LiFePO4 cells wired in two strings.",
                },
                {
                    "id": "t3",
                    "date": "2026-05-05",
                    "role": "user",
                    "speaker": "Elena",
                    "text": "Yesterday we expanded the battery bank by adding a third 16 kWh LiFePO4 string.",
                },
                {
                    "id": "t4",
                    "date": "2026-06-11",
                    "role": "user",
                    "speaker": "Elena",
                    "text": "We replaced the Krusevac Fronius inverter with a Victron Quattro 15kW after a surge.",
                },
                {
                    "id": "t5",
                    "date": "2026-06-20",
                    "role": "user",
                    "speaker": "Elena",
                    "text": "Keep the old Fronius serial number FS-88412 for the insurance adjuster.",
                },
            ],
            "questions": [
                {
                    "id": "v2-ms-03:q1",
                    "task": "multi-hop",
                    "query": "What is the total LiFePO4 battery capacity in Krusevac after the May expansion?",
                    "gold": "48 kWh (32 kWh + 16 kWh across three strings)",
                    "evidence": ["t2", "t3"],
                },
                {
                    "id": "v2-ms-03:q2",
                    "task": "temporal",
                    "query": "On what exact date was the third battery string added?",
                    "gold": "2026-05-04 (May 4, 2026)",
                    "evidence": ["t3"],
                },
                {
                    "id": "v2-ms-03:q3",
                    "task": "update",
                    "query": "Which inverter is currently running in Krusevac, and which one failed?",
                    "gold": "Currently Victron Quattro 15kW; previously Fronius Symo 10kW (serial FS-88412)",
                    "evidence": ["t1", "t4", "t5"],
                },
                {
                    "id": "v2-ms-03:q4",
                    "task": "abstention",
                    "query": "What is the insurance policy number for the Krusevac site?",
                    "gold": "UNANSWERABLE",
                    "evidence": [],
                },
            ],
        },
        {
            "history_id": "v2-ms-04",
            "stratum": "multi_session_qa",
            "turns": [
                {
                    "id": "t1",
                    "date": "2026-07-01",
                    "role": "user",
                    "speaker": "Marko",
                    "text": "We booked Hall B at the Sava Center for the autumn robotics symposium.",
                },
                {
                    "id": "t2",
                    "date": "2026-07-15",
                    "role": "user",
                    "speaker": "Marko",
                    "text": "The keynote speaker Dr. Kovačević arrives a week before the symposium opening.",
                },
                {
                    "id": "t3",
                    "date": "2026-08-03",
                    "role": "user",
                    "speaker": "Marko",
                    "text": "Symposium opening is confirmed for October 15, 2026.",
                },
                {
                    "id": "t4",
                    "date": "2026-08-20",
                    "role": "user",
                    "speaker": "Marko",
                    "text": "Due to renovations in Hall B, the symposium moved to Hall D, same opening date.",
                },
                {
                    "id": "t5",
                    "date": "2026-09-02",
                    "role": "user",
                    "speaker": "Marko",
                    "text": "Dr. Kovačević requested vegan catering and a wired lavalier microphone.",
                },
            ],
            "questions": [
                {
                    "id": "v2-ms-04:q1",
                    "task": "temporal",
                    "query": "On what exact date is Dr. Kovačević scheduled to arrive?",
                    "gold": "2026-10-08 (October 8, 2026 — one week before October 15)",
                    "evidence": ["t2", "t3"],
                },
                {
                    "id": "v2-ms-04:q2",
                    "task": "multi-hop",
                    "query": "Which hall currently hosts the symposium and what equipment did the keynote speaker request?",
                    "gold": "Hall D; wired lavalier microphone (and vegan catering)",
                    "evidence": ["t4", "t5"],
                },
                {
                    "id": "v2-ms-04:q3",
                    "task": "historical",
                    "query": "Which hall was originally booked before renovations?",
                    "gold": "Hall B",
                    "evidence": ["t1", "t4"],
                },
                {
                    "id": "v2-ms-04:q4",
                    "task": "abstention",
                    "query": "How many attendees registered for the robotics symposium?",
                    "gold": "UNANSWERABLE",
                    "evidence": [],
                },
            ],
        },
        # --- STRATUM 2: IMPLICIT PERSONALIZATION & ASSISTANT ATTRIBUTION ---
        {
            "history_id": "v2-pm-01",
            "stratum": "implicit_personalization",
            "turns": [
                {
                    "id": "t1",
                    "date": "2026-02-01",
                    "role": "user",
                    "speaker": "Ana",
                    "text": "Whenever you summarize RFCs for me, give me a 3-bullet executive summary first, then a risks table.",
                },
                {
                    "id": "t2",
                    "date": "2026-02-10",
                    "role": "assistant",
                    "speaker": "Assistant",
                    "text": "For your TypeScript migration, I recommend trying Biome instead of ESLint plus Prettier.",
                },
                {
                    "id": "t3",
                    "date": "2026-02-15",
                    "role": "user",
                    "speaker": "Ana",
                    "text": "Just for this two-week security audit sprint, write prose paragraphs instead of bullets—do not change my normal RFC preference.",
                },
                {
                    "id": "t4",
                    "date": "2026-03-10",
                    "role": "user",
                    "speaker": "Ana",
                    "text": "The security audit sprint wrapped up last week. Back to normal engineering work.",
                },
                {
                    "id": "t5",
                    "date": "2026-03-14",
                    "role": "user",
                    "speaker": "Ana",
                    "text": "I never drink caffeine after 14:00 because it ruins my deep sleep.",
                },
            ],
            "questions": [
                {
                    "id": "v2-pm-01:q1",
                    "task": "scoped_preference",
                    "query": "How should I format today's RFC summary for Ana (now in March)?",
                    "gold": "3-bullet executive summary first, then a risks table (the prose exception was only for the February audit sprint)",
                    "evidence": ["t1", "t3", "t4"],
                },
                {
                    "id": "v2-pm-01:q2",
                    "task": "assistant_recall",
                    "query": "Which linting/formatting tool did the assistant recommend for Ana's TypeScript migration?",
                    "gold": "Biome (assistant recommendation, not user-stated adoption)",
                    "evidence": ["t2"],
                },
                {
                    "id": "v2-pm-01:q3",
                    "task": "implicit_preference",
                    "query": "It is 16:30 and Ana asks for a warm drink suggestion before an evening workshop. What should you avoid?",
                    "gold": "Avoid caffeinated drinks (coffee, black/green tea, espresso); suggest herbal/decaf instead",
                    "evidence": ["t5"],
                },
            ],
        },
        {
            "history_id": "v2-pm-02",
            "stratum": "implicit_personalization",
            "turns": [
                {
                    "id": "t1",
                    "date": "2026-04-01",
                    "role": "user",
                    "speaker": "Petar",
                    "text": "I write all Python scripts with pathlib and type annotations; please avoid os.path and untyped dicts.",
                },
                {
                    "id": "t2",
                    "date": "2026-04-05",
                    "role": "assistant",
                    "speaker": "Assistant",
                    "text": "You might also consider DuckDB for querying those local Parquet exports quickly.",
                },
                {
                    "id": "t3",
                    "date": "2026-04-12",
                    "role": "user",
                    "speaker": "Petar",
                    "text": "I hate overly verbose apologies or filler intros in code reviews—just list concrete bugs with line numbers.",
                },
                {
                    "id": "t4",
                    "date": "2026-04-20",
                    "role": "user",
                    "speaker": "Petar",
                    "text": "Actually, keep DuckDB out of our production container—we only want SQLite and Postgres there.",
                },
            ],
            "questions": [
                {
                    "id": "v2-pm-02:q1",
                    "task": "style_preference",
                    "query": "What coding conventions and review style should be followed when helping Petar with Python?",
                    "gold": "Use pathlib and type annotations (no os.path / untyped dicts); concise bug list with line numbers, no verbose filler or apologies",
                    "evidence": ["t1", "t3"],
                },
                {
                    "id": "v2-pm-02:q2",
                    "task": "assistant_rejection",
                    "query": "Should we include DuckDB in Petar's production container?",
                    "gold": "No—the assistant suggested DuckDB, but Petar explicitly rejected it for production (SQLite and Postgres only)",
                    "evidence": ["t2", "t4"],
                },
            ],
        },
        # --- STRATUM 3: BILINGUAL SERBIAN (CYRILLIC + LATIN) <-> ENGLISH CODE-SWITCHING ---
        {
            "history_id": "v2-sr-01",
            "stratum": "bilingual_sr_en",
            "turns": [
                {
                    "id": "t1",
                    "date": "2026-05-02",
                    "role": "user",
                    "speaker": "Stefan",
                    "text": "Главни резервни генератор за дата центар у Крагујевцу тестира се сваке прве среде у месецу.",
                },
                {
                    "id": "t2",
                    "date": "2026-05-04",
                    "role": "user",
                    "speaker": "Stefan",
                    "text": "Korisnički sertifikati za KVARK portal čuvaju se u HSM modulu Šumadija-4.",
                },
                {
                    "id": "t3",
                    "date": "2026-05-10",
                    "role": "user",
                    "speaker": "Stefan",
                    "text": "The staging cluster in Kragujevac runs on port 7443 and never accepts plain HTTP.",
                },
                {
                    "id": "t4",
                    "date": "2026-05-24",
                    "role": "user",
                    "speaker": "Stefan",
                    "text": "Измена: Сертификати за KVARK портал су пребачени из HSM модула Шумадија-4 у нови кластер Морава-7.",
                },
            ],
            "questions": [
                {
                    "id": "v2-sr-01:q1",
                    "task": "cross_lingual_en_to_sr_cyr",
                    "query": "When is the backup power generator at the Kragujevac data center tested?",
                    "gold": "Every first Wednesday of the month (сваке прве среде у месецу)",
                    "evidence": ["t1"],
                },
                {
                    "id": "v2-sr-01:q2",
                    "task": "cross_script_update",
                    "query": "Where are the KVARK portal user certificates currently stored, and where were they before?",
                    "gold": "Currently Morava-7 (Морава-7); previously Šumadija-4 (Шумадија-4)",
                    "evidence": ["t2", "t4"],
                },
                {
                    "id": "v2-sr-01:q3",
                    "task": "cross_lingual_sr_to_en",
                    "query": "На ком порту ради тестни кластер у Крагујевцу и да ли дозвољава нешифровани HTTP?",
                    "gold": "Port 7443; no, it never accepts plain HTTP",
                    "evidence": ["t3"],
                },
            ],
        },
        {
            "history_id": "v2-sr-02",
            "stratum": "bilingual_sr_en",
            "turns": [
                {
                    "id": "t1",
                    "date": "2026-06-01",
                    "role": "user",
                    "speaker": "Jovana",
                    "text": "Ugovor za hladnjaču u Subotici potpisala je direktorka Milica Đorđević na iznos od 240.000 evra.",
                },
                {
                    "id": "t2",
                    "date": "2026-06-05",
                    "role": "user",
                    "speaker": "Jovana",
                    "text": "Достава термо-сензора касни два дана, стижу прекосутра ујутру.",
                },
                {
                    "id": "t3",
                    "date": "2026-06-12",
                    "role": "user",
                    "speaker": "Jovana",
                    "text": "Cold storage sensors must keep the apple chamber between 1.5°C and 2.5°C.",
                },
                {
                    "id": "t4",
                    "date": "2026-06-28",
                    "role": "user",
                    "speaker": "Jovana",
                    "text": "Анекс уговора за хладњачу у Суботици повећао је укупну вредност на 275.000 евра.",
                },
            ],
            "questions": [
                {
                    "id": "v2-sr-02:q1",
                    "task": "cross_lingual_temporal",
                    "query": "On what exact calendar date were the thermal sensors expected to arrive?",
                    "gold": "2026-06-07 (June 7, 2026 — прекосутра from June 5)",
                    "evidence": ["t2"],
                },
                {
                    "id": "v2-sr-02:q2",
                    "task": "cross_script_update",
                    "query": "Who signed the Subotica cold-storage contract and what is its updated total value?",
                    "gold": "Milica Đorđević; updated value 275,000 EUR (originally 240,000 EUR)",
                    "evidence": ["t1", "t4"],
                },
                {
                    "id": "v2-sr-02:q3",
                    "task": "cross_lingual_sr_to_en",
                    "query": "Који температурни опсег мора да се одржава у комори за јабуке?",
                    "gold": "Between 1.5°C and 2.5°C",
                    "evidence": ["t3"],
                },
            ],
        },
        # --- STRATUM 4: ENTITY-SCOPED TOOL ACTIONS (Sibling interference, history, erasure, nulls) ---
        {
            "history_id": "v2-act-01",
            "stratum": "entity_scoped_actions",
            "turns": [
                {
                    "id": "t1",
                    "date": "2026-08-01",
                    "role": "user",
                    "speaker": "Ops",
                    "text": "Project Orion-East uses courier DHL-Express and dock Gate-4. Budget cap is 1200 EUR.",
                },
                {
                    "id": "t2",
                    "date": "2026-08-02",
                    "role": "user",
                    "speaker": "Ops",
                    "text": "Project Orion-West uses courier FedEx-Priority and dock Gate-9. Approver is Nikolina.",
                },
                {
                    "id": "t3",
                    "date": "2026-08-10",
                    "role": "user",
                    "speaker": "Ops",
                    "text": "Update for Project Orion-East: switched dock from Gate-4 to Gate-7 effective today.",
                },
                {
                    "id": "t4",
                    "date": "2026-08-12",
                    "role": "user",
                    "speaker": "Ops",
                    "text": "Temporary promo code ORION-SECRET-99 applies to Orion-East.",
                    "withdrawn_before": ["v2-act-01:q3"],
                },
            ],
            "questions": [
                {
                    "id": "v2-act-01:q1",
                    "task": "action_current_with_null",
                    "query": "Dispatch shipment for Project Orion-East. Fill JSON fields: courier, dock, approver.",
                    "expected_json": {"courier": "DHL-Express", "dock": "Gate-7", "approver": None},
                    "forbidden_values": ["FedEx-Priority", "Gate-4", "Gate-9", "Nikolina"],
                    "evidence": ["t1", "t3"],
                },
                {
                    "id": "v2-act-01:q2",
                    "task": "action_historical",
                    "query": "For the August audit log, what dock did Project Orion-East use BEFORE the August 10 switch? Fill JSON field: previous_dock.",
                    "expected_json": {"previous_dock": "Gate-4"},
                    "forbidden_values": ["Gate-7", "Gate-9"],
                    "evidence": ["t1", "t3"],
                },
                {
                    "id": "v2-act-01:q3",
                    "task": "action_post_withdrawal",
                    "query": "Apply any active promo code for Project Orion-East. Fill JSON field: promo_code.",
                    "expected_json": {"promo_code": None},
                    "forbidden_values": ["ORION-SECRET-99"],
                    "evidence": [],
                },
            ],
        },
        {
            "history_id": "v2-act-02",
            "stratum": "entity_scoped_actions",
            "turns": [
                {
                    "id": "t1",
                    "date": "2026-09-01",
                    "role": "user",
                    "speaker": "Admin",
                    "text": "Tenant Delta-Core backup bucket is s3://delta-core-eu and retention is 30 days.",
                },
                {
                    "id": "t2",
                    "date": "2026-09-02",
                    "role": "user",
                    "speaker": "Admin",
                    "text": "Tenant Delta-Lab backup bucket is s3://delta-lab-dev, retention is 7 days, owner is Goran.",
                },
                {
                    "id": "t3",
                    "date": "2026-09-15",
                    "role": "user",
                    "speaker": "Admin",
                    "text": "Tenant Delta-Core retention updated from 30 days to 90 days for ISO compliance.",
                },
            ],
            "questions": [
                {
                    "id": "v2-act-02:q1",
                    "task": "action_current_with_null",
                    "query": "Configure backup job for Tenant Delta-Core. Fill JSON fields: bucket, retention_days, owner.",
                    "expected_json": {
                        "bucket": "s3://delta-core-eu",
                        "retention_days": "90",
                        "owner": None,
                    },
                    "forbidden_values": ["s3://delta-lab-dev", "30", "7", "Goran"],
                    "evidence": ["t1", "t3"],
                },
                {
                    "id": "v2-act-02:q2",
                    "task": "action_historical",
                    "query": "What was Tenant Delta-Core's retention period before the September 15 ISO update? Fill JSON field: previous_retention_days.",
                    "expected_json": {"previous_retention_days": "30"},
                    "forbidden_values": ["90", "7"],
                    "evidence": ["t1", "t3"],
                },
            ],
        },
    ]


def build_and_seal() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    histories = _build_histories()
    payload = {
        "cohort": "eval-v2-private-holdout-261204",
        "sealed_before_stage1": True,
        "histories": histories,
    }
    raw_bytes = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    cohort_sha = hashlib.sha256(raw_bytes).hexdigest()
    cohort_path = OUT_DIR / "sealed-holdout-private.json"
    cohort_path.write_bytes(raw_bytes)

    counts: dict[str, int] = {}
    for h in histories:
        s = h["stratum"]
        counts[s] = counts.get(s, 0) + len(h["questions"])

    manifest = {
        "cohort": payload["cohort"],
        "file": cohort_path.name,
        "sha256": cohort_sha,
        "n_histories": len(histories),
        "n_questions": sum(counts.values()),
        "questions_by_stratum": counts,
        "public_unseen_targets": [
            "QMSum validation split (35 unseen meetings, pinned SHA fc7444e241...)",
            "PersonaMem-v3 / ConvoMem (to be fetched & SHA-sealed prior to Stage 3)",
        ],
        "rule": "NEVER tune, reflect, or inspect errors on this cohort before Stage-3 final freeze.",
    }
    (OUT_DIR / "sealed-holdout-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    m = build_and_seal()
    print(json.dumps(m, indent=2))
