"""Compare the prior approved LoCoMo run to verified source rendering."""
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

SUITE = Path(__file__).resolve().parents[3] / "tmp/deepseek-suite-50"
sys.path.insert(0, str(SUITE / "native-comparison"))
from locomo import inputs
from paid import Budget, LIMIT, ReaderClient, ledger, p

ORIGINAL = SUITE / "native-comparison/gluomem/conv-47/locomo-human"
FIRST_OUT = SUITE / "locomo-source-replay"
OUT = FIRST_OUT
STORES = OUT / "stores"
STORE_SHA = "89289aca76ed55b69536125ddfb87fc5086aba619655e33fe87a2d76b8df2ef7"
FRAME_RECORDED = re.compile(r"(?m)^\[frame recorded [^\]\n]+\] ")
CAP = 250_000
# Serialized messages are capped at 48 KiB, leaving margin for provider framing.
# Even 64 Ki prompt tokens at $0.30/M plus 512 output at $1.20/M fit inside this hold.
HOLD = 25_000


class ReplayBudget(Budget):
    def begin(self, task):
        self.check()
        with ledger() as db:
            db.execute("BEGIN IMMEDIATE")
            total, replay = db.execute(
                "SELECT COALESCE(SUM(COALESCE(actual,held)),0), "
                "COALESCE(SUM(CASE WHEN job = ? THEN COALESCE(actual,held) ELSE 0 END),0) FROM calls",
                (OUT.name,),
            ).fetchone()
            if total + HOLD > LIMIT or replay + HOLD > CAP:
                raise RuntimeError("shared OpenRouter budget exhausted")
            self.row = db.execute("INSERT INTO calls(job,task,held) VALUES (?,?,?)",
                                  (OUT.name, task, HOLD)).lastrowid
        self.calls += 1
        self.task = task
        p.append(OUT / "calls.jsonl", dict(call=self.calls, task=task, status="started"))

    def finish(self, model, usage, finish, generation_id=None):
        super().finish(model, usage, finish, generation_id)
        if usage["cost"] > HOLD / 1_000_000:
            raise RuntimeError("provider cost exceeded its replay reservation")


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def packet(text):
    kept = []
    size = 0
    for line in text.splitlines(keepends=True):
        size += len(line.encode())
        if size > 8192:
            break
        kept.append(line)
    return "".join(kept)


def prepare():
    cfg, adapter, conv, samples = inputs()
    prior = lines(ORIGINAL / "reader-evidence.jsonl")
    assert [r["id"] for r in prior] == [s.id for s in samples]
    source = ORIGINAL / "stores" / f"{conv.conv_id}.mind"
    assert source.with_suffix(".mind-wal").stat().st_size == 0
    original_sha = p.digest(source)
    assert original_sha == STORE_SHA
    STORES.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, STORES / source.name)
    assert p.digest(STORES / source.name) == original_sha
    encoder = p.make_embedder(cfg)
    captured = []

    def capture(_, context):
        captured.append(context)
        return p.AnswerResult(text="", prompt_tokens=0, completion_tokens=0)

    def retriever(enabled):
        return p.GluoMemRetriever(cfg, db_dir=STORES, answer_fn=capture, content_to_dias={},
                                  embedder=encoder, include_sources=enabled)

    baseline, lookup = retriever(False), retriever(True)
    diffs = []
    rank_diffs = []
    source_packets = 0
    for sample, old in zip(samples, prior, strict=True):
        captured.clear()
        plain = baseline.answer(sample)
        if packet(captured[0] if captured else "") != old["evidence"]:
            diffs.append(sample.id)
        captured.clear()
        read_started = time.monotonic()
        augmented = lookup.answer(sample)
        search_s = time.monotonic() - read_started
        if [r.frame_id for r in plain.retrieved] != [r.frame_id for r in augmented.retrieved]:
            rank_diffs.append(sample.id)
        raw = captured[0] if captured else ""
        if OUT == FIRST_OUT:
            raw = FRAME_RECORDED.sub("", raw)
        evidence = packet(raw)
        witnesses = sum(line.startswith("Source [") for line in evidence.splitlines())
        source_packets += witnesses > 0
        p.append(OUT / "packets.jsonl", dict(id=sample.id, evidence=evidence, source_lines=witnesses,
                                            raw_bytes=len(raw.encode()), search_s=search_s))
    assert p.digest(source) == original_sha
    meta = dict(dataset_sha256=adapter.sha, original_store_sha256=original_sha, identical_baseline=150-len(diffs),
                changed_baseline_ids=diffs, ranking_differences=rank_diffs, source_packets=source_packets,
                packets_sha256=p.digest(OUT / "packets.jsonl"))
    if OUT != FIRST_OUT:
        original = lines(FIRST_OUT / "packets.jsonl")
        revised = lines(OUT / "packets.jsonl")
        changed = []
        for then, now in zip(original, revised, strict=True):
            assert then["id"] == now["id"] and then["source_lines"] == now["source_lines"]
            normalized = FRAME_RECORDED.sub("", now["evidence"])
            assert normalized == then["evidence"]
            if then["evidence"] != now["evidence"]:
                changed.append(now["id"])
        meta.update(changed_packets=changed, reused_packets=len(samples)-len(changed),
                    initial_packets_sha256=p.digest(FIRST_OUT / "packets.jsonl"))
    p.dump(OUT / "preflight.json", meta)
    print(json.dumps(meta), flush=True)


def generate(client, budget, stage, messages, limit):
    if len(json.dumps(messages).encode()) > 48 * 1024 or limit > 512:
        raise ValueError("request exceeds reserved prompt bound")
    for attempt in range(3):
        try:
            return p.chat(client, budget, stage, messages, limit).text
        except Exception as exc:
            if attempt == 2 or not (isinstance(exc, p.httpx.TransportError) or str(exc) in {
                "OpenRouter HTTP 408", "OpenRouter HTTP 429", "OpenRouter HTTP 500", "OpenRouter HTTP 502",
                "OpenRouter HTTP 503", "OpenRouter HTTP 504",
            }):
                raise
            time.sleep(2 ** attempt)


def live():
    _, adapter, _, samples = inputs()
    meta = json.loads((OUT / "preflight.json").read_bytes())
    path = OUT / "packets.jsonl"
    assert meta["dataset_sha256"] == adapter.sha and meta["original_store_sha256"] == STORE_SHA
    assert p.digest(path) == meta["packets_sha256"]
    assert meta["identical_baseline"] == 150 and not meta["ranking_differences"]
    prepared = lines(path)
    assert [r["id"] for r in prepared] == [s.id for s in samples]
    prior = {}
    changed = None
    if OUT != FIRST_OUT:
        assert p.digest(FIRST_OUT / "packets.jsonl") == meta["initial_packets_sha256"]
        old_packets = lines(FIRST_OUT / "packets.jsonl")
        earlier_results = lines(FIRST_OUT / "qa.jsonl")
        changed = set(meta["changed_packets"])
        assert [r["id"] for r in earlier_results] == [s.id for s in samples]
        for old, new in zip(old_packets, prepared, strict=True):
            assert old["id"] == new["id"]
            assert (new["id"] in changed) == (new["evidence"] != old["evidence"])
        prior = {r["id"]: r for r in earlier_results}
    key = os.environ.get("OPENROUTER_API_KEY") or p.dotenv_values(p.WORK.parent / ".env.local")["OPENROUTER_API_KEY"]
    budget = ReplayBudget(OUT)
    with (OUT / "live.started").open("x", encoding="utf-8"):
        pass
    with ReaderClient(headers={"Authorization": "Bearer " + key}, timeout=180, follow_redirects=False) as client:
        for index, (sample, row) in enumerate(zip(samples, prepared, strict=True), 1):
            if changed is not None and sample.id not in changed:
                previous = prior[sample.id]
                p.append(OUT / "qa.jsonl", {**previous, "reused": True})
                continue
            first = time.monotonic()
            result = dict(id=sample.id, category=sample.category_name, search_s=row["search_s"],
                          raw_bytes=row["raw_bytes"], visible_bytes=len(row["evidence"].encode()),
                          source_lines=row["source_lines"])
            try:
                answer = generate(client, budget, "reader", p.reader_messages(sample.reader_question, row["evidence"]), 512)
                result.update(answer=answer, qa_s=row["search_s"] + time.monotonic() - first)
                judge = ("Judge whether the prediction conveys the reference answer. Allow equivalent wording, extra "
                         "detail and different date formats. Return yes or no.\n" +
                         json.dumps(dict(question=sample.question, reference=sample.gold, prediction=answer)))
                start_judge = time.monotonic()
                grade = generate(client, budget, "judge", [dict(role="user", content=judge)], 256).lower()
                if grade not in ("yes", "no"):
                    raise ValueError("invalid judge verdict")
                result.update(status="scored", score=int(grade == "yes"), judge_s=time.monotonic()-start_judge)
            except Exception as exc:
                if str(exc) in ("shared OpenRouter budget exhausted", "provider cost exceeded its replay reservation"):
                    raise
                result.update(status="failed", error=type(exc).__name__)
            p.append(OUT / "qa.jsonl", result)
            if index % 25 == 0:
                print(f"Completed {index} questions", flush=True)


def summarize():
    base = lines(ORIGINAL / "qa.jsonl")
    current = lines(OUT / "qa.jsonl")
    assert len(base) == len(current) == 150
    assert len({row["id"] for row in current}) == 150
    failures = Counter(r["status"] for r in current if r["status"] != "scored")
    pairs = Counter()
    categories = {}
    gains, losses = [], []
    for earlier, now in zip(base, current, strict=True):
        assert earlier["id"] == now["id"] and earlier["category"] == now["category"]
        older, newer = earlier.get("score"), now.get("score")
        verdict = "unscored" if newer is None else {
            (0, 0): "neither", (0, 1): "gained", (1, 0): "lost", (1, 1): "both"
        }[older, newer]
        pairs[verdict] += 1
        categories.setdefault(now["category"], Counter())[verdict] += 1
        if verdict == "gained":
            gains.append(now["id"])
        elif verdict == "lost":
            losses.append(now["id"])

    def metrics(rows, key):
        values = sorted(r[key] for r in rows if key in r and r["status"] == "scored")
        return dict(median=statistics.median(values), p95=values[math.ceil(0.95*len(values))-1])

    calls = lines(OUT / "calls.jsonl")
    stages = {}
    started = {}
    for row in calls:
        if row.get("status") == "started":
            started[row["call"]] = row["task"]
            stages.setdefault(row["task"], Counter())["attempts"] += 1
        elif row.get("status") == "returned":
            stage = stages[started[row["call"]]]
            usage = row["usage"]
            stage.update(receipts=1, prompt=usage["prompt_tokens"], completion=usage["completion_tokens"])
            stage["usd"] += Decimal(str(usage["cost"]))
    with ledger() as db:
        reservations = db.execute(
            "SELECT COUNT(*), SUM(COALESCE(actual,held)), "
            "SUM(CASE WHEN actual IS NULL THEN held ELSE 0 END) FROM calls WHERE job=?",
            (OUT.name,),
        ).fetchone()
    assert reservations[0] == len(started)
    for r in current:
        assert r["visible_bytes"] <= 8192
    baseline_packets = lines(ORIGINAL / "reader-evidence.jsonl")
    candidate_packets = lines(OUT / "packets.jsonl")
    missing_dates = 0
    missing_date_packets = 0
    for prior, updated in zip(baseline_packets, candidate_packets, strict=True):
        assert prior["id"] == updated["id"]
        old_lines = prior["evidence"].splitlines()
        witnesses = []
        for line in updated["evidence"].splitlines():
            if line.startswith("Source ["):
                witnesses[-1] = (True, witnesses[-1][1])
            else:
                witnesses.append((False, line.startswith("[frame recorded ")))
        missing = sum(line.startswith("[observed ") and not (witness or recorded)
                      for line, (witness, recorded) in zip(old_lines, witnesses, strict=True))
        missing_dates += missing
        missing_date_packets += missing > 0
    baseline_totals = json.loads((ORIGINAL.parents[2] / "locomo-measurements.json").read_bytes())
    newly_scored = [r for r in current if not r.get("reused")]
    result = dict(preflight=json.loads((OUT / "preflight.json").read_bytes()), pairs=pairs,
                  categories=categories, gained_ids=gains, lost_ids=losses, failures=failures,
                  baseline=baseline_totals["systems"]["gluomem"], ask_s=metrics(newly_scored, "qa_s"),
                  search_s=metrics(newly_scored, "search_s"), judge_s=metrics(newly_scored, "judge_s"),
                  stages=stages, ledger_job_microusd=reservations[1], pending_microusd=reservations[2],
                  source_lines=sum(r["source_lines"] for r in current),
                  lost_fallback_dates=missing_dates, packets_with_lost_fallback_dates=missing_date_packets,
                  packets_clipped=sum(r["raw_bytes"] > r["visible_bytes"] for r in current))
    if OUT != FIRST_OUT:
        previous = lines(FIRST_OUT / "qa.jsonl")
        result["reused_answers"] = len(current)-len(newly_scored)
        result["paired_to_first"] = Counter(
            f"{a.get('score')}->{b.get('score')}" for a, b in zip(previous, current, strict=True)
        )
    output = json.dumps(result, default=str, indent=2) + "\n"
    (OUT / "measurements.json").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    if "--post-fix" in sys.argv[2:]:
        OUT = SUITE / "locomo-source-replay-post-fix"
        STORES = OUT / "stores"
        CAP = 210_000
    {"prepare": prepare, "live": live, "summarize": summarize}[sys.argv[1]]()
