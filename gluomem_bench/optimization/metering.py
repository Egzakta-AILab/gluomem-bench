"""Bounded inference for the writer and retrieval research campaign. Currency is USD."""

import hashlib
import json
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from http.client import HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

STUDENT = "deepseek/deepseek-v4.1-flash-1017"
# The original $50 campaign has a separate $2 allowance outside this shared ledger.
SHARED_LIMIT = 48_000_000
_scope = ContextVar("memory_research_scope", default=("", "", ""))


@contextmanager
def trace_scope(stage, *, case_id="", candidate=""):
    digest = hashlib.sha256(candidate.encode()).hexdigest() if candidate else ""
    token = _scope.set((stage, case_id, digest))
    try:
        yield
    finally:
        _scope.reset(token)


def micros(usd):
    return rounded(Decimal(str(usd)) * 1_000_000)


def rounded(value):
    if not value.is_finite() or value < 0:
        raise ValueError("Expected a finite nonnegative amount")
    return int(value.to_integral_value(rounding=ROUND_CEILING))


@dataclass(frozen=True)
class Rates:
    input: Decimal  # USD per million tokens
    output: Decimal
    context: int  # Verified total input ceiling for this SKU

    def __post_init__(self):
        for value in (self.input, self.output):
            if not value.is_finite() or value <= 0:
                raise ValueError("Both standard service-tier rate ceilings must be positive")
        if self.context <= 0:
            raise ValueError("The model's verified input ceiling is required")

    def charge(self, inputs, outputs):
        if any(type(n) is not int or n < 0 for n in (inputs, outputs)):
            raise ValueError("Invalid token count")
        return rounded(self.input * inputs + self.output * outputs)


class Ledger:
    def __init__(self, path: Path, run: str, cap: int, fingerprint: str):
        if not run or not 0 < cap <= SHARED_LIMIT:
            raise ValueError("Invalid run name or cap")
        self.uri = path.resolve().as_uri() + "?mode=rw"
        self.run, self.cap = run, cap
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("SELECT id, job, task, actual, held, prompt, completion FROM calls LIMIT 0")
            db.execute("""CREATE TABLE IF NOT EXISTS optimization_runs
                       (run TEXT PRIMARY KEY, cap INTEGER NOT NULL, fingerprint TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS optimization_usage
                       (id INTEGER PRIMARY KEY, run TEXT, role TEXT, model TEXT, payload_hash TEXT,
                        status TEXT, elapsed_ms INTEGER, receipt TEXT, accounting TEXT,
                        stage TEXT, case_id TEXT, candidate_hash TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS optimization_receipts
                       (id INTEGER PRIMARY KEY, served_model TEXT, cached_tokens INTEGER,
                        reasoning_tokens INTEGER, standard_estimate_micros INTEGER)""")
            if db.execute("SELECT 1 FROM optimization_runs WHERE run=?", (run,)).fetchone():
                raise ValueError("Run name already used; inspect receipts before a new run")
            db.execute("INSERT INTO optimization_runs VALUES (?,?,?)", (run, cap, fingerprint))

    def connect(self):
        return sqlite3.connect(self.uri, uri=True, timeout=30)

    def reserve(self, role, model, digest, hold):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            global_used, run_used = db.execute(
                """SELECT COALESCE(SUM(COALESCE(actual,held)),0),
                   COALESCE(SUM(CASE WHEN job=? THEN COALESCE(actual,held) ELSE 0 END),0)
                   FROM calls""",
                ("optimization/" + self.run,),
            ).fetchone()
            if global_used + hold > SHARED_LIMIT or run_used + hold > self.cap:
                raise RuntimeError("Budget exhausted before dispatch; check outstanding holds")
            row = db.execute(
                "INSERT INTO calls(job,task,held) VALUES (?,?,?)",
                ("optimization/" + self.run, role, hold),
            ).lastrowid
            db.execute(
                """INSERT INTO optimization_usage VALUES
                       (?,?,?,?,?,'pending',NULL,NULL,NULL,?,?,?)""",
                (row, self.run, role, model, digest, *_scope.get()),
            )
            return row

    def settle(self, row, cost, prompt, output, elapsed, receipt, accounting, *, details):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            hold, actual = db.execute("SELECT held,actual FROM calls WHERE id=?", (row,)).fetchone()
            if actual is not None:
                raise RuntimeError("Duplicate provider settlement")
            db.execute(
                "UPDATE calls SET actual=?,prompt=?,completion=? WHERE id=?",
                (cost, prompt, output, row),
            )
            db.execute(
                """UPDATE optimization_usage SET status='received', elapsed_ms=?,
                       receipt=?,accounting=? WHERE id=?""",
                (elapsed, receipt, accounting, row),
            )
            db.execute("INSERT INTO optimization_receipts VALUES (?,?,?,?,?)", (row, *details))
        if cost > hold:
            raise RuntimeError("Provider charge exceeded configured ceiling; verify model rates")


class MeteredModel:
    """No transparent retry. Ambiguous responses retain their full reservation."""

    def __init__(self, *, role, key, model, rates, ledger, client):
        if role not in {"teacher", "student"} or not key or not model:
            raise ValueError("Provider role, credential and explicit model ID required")
        if role == "student" and model != STUDENT:
            raise ValueError("Student must match the pinned DeepSeek control")
        self.role, self.key, self.model = role, key, model
        self.rates, self.ledger, self.client = rates, ledger, client

    def __call__(self, messages, *, max_output_tokens):
        if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= self.rates.context:
            raise ValueError("Invalid output token limit")
        if not messages or any(
            m.get("role") not in {"system", "user", "assistant", "developer"}
            or not isinstance(m.get("content"), str)
            for m in messages
        ):
            raise ValueError("This campaign accepts text messages only")
        if self.role == "teacher":
            url = "https://api.openai.com/v1/responses"
            body = dict(
                model=self.model,
                input=messages,
                max_output_tokens=max_output_tokens,
                store=False,
                service_tier="default",
            )
        else:
            url = "https://openrouter.ai/api/v1/chat/completions"
            body = dict(
                model=self.model,
                messages=messages,
                max_tokens=max_output_tokens,
                temperature=0,
                reasoning={"enabled": False},
                provider={
                    "data_collection": "deny",
                    "max_price": {
                        "prompt": float(self.rates.input),
                        "completion": float(self.rates.output),
                        "request": 0,
                    },
                },
            )
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        hold = self.rates.charge(self.rates.context, max_output_tokens)
        row = self.ledger.reserve(self.role, self.model, digest, hold)
        start = time.monotonic()
        result = self.client(url, body, self.key)
        usage = result["usage"]
        estimate = None
        if self.role == "teacher":
            prompt, output = usage["input_tokens"], usage["output_tokens"]
            cost = self.rates.charge(prompt, output)
            accounting = "rate_ceiling"
            cached = (usage.get("input_tokens_details") or {}).get("cached_tokens")
            reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens")
            if self.model == "gpt-6.1-terra":
                # Standard non-regional list estimate. Receipt ceilings cover cache-write premiums.
                cached_input = cached or 0
                input_rate = 2 if prompt > 272_000 else 1
                output_rate = Decimal("7.5") if prompt > 272_000 else Decimal("5")
                estimate = rounded(
                    (prompt - Decimal(".95") * cached_input) * input_rate + output * output_rate
                )
        else:
            prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
            self.rates.charge(prompt, output)  # Validate receipt counts before settlement.
            cost = micros(usage["cost"])
            accounting = "provider_receipt"
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        served = result.get("model")
        self.ledger.settle(
            row,
            cost,
            prompt,
            output,
            int((time.monotonic() - start) * 1000),
            result["id"],
            accounting,
            details=(served, cached, reasoning, estimate),
        )
        if served != self.model:
            dated_teacher = (
                self.role == "teacher"
                and isinstance(served, str)
                and re.fullmatch(re.escape(self.model) + r"-\d{4}-\d{2}-\d{2}", served)
            )
            if not dated_teacher:
                raise RuntimeError("Unexpected returned SKU; inspect the provider receipt")
        with closing(self.ledger.connect()) as db:
            versions = db.execute(
                """SELECT COUNT(DISTINCT served_model)
                FROM optimization_usage JOIN optimization_receipts USING(id)
                WHERE run=? AND role=?""",
                (self.ledger.run, self.role),
            ).fetchone()[0]
        if versions != 1:
            raise RuntimeError("Served model version changed during run")
        if self.role == "student":
            choice = result["choices"][0]
            answer = choice["message"].get("content") if choice["finish_reason"] == "stop" else None
        else:
            answer = (
                "".join(
                    part["text"]
                    for msg in result["output"]
                    if msg["type"] == "message"
                    for part in msg["content"]
                    if part["type"] == "output_text"
                )
                if result.get("status") == "completed"
                else None
            )
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Incomplete {self.role} response; usage charged on row {row}")
        return answer


def post_json(url, body, key):
    endpoint = urlsplit(url)
    with closing(HTTPSConnection(endpoint.hostname, timeout=180)) as conn:
        conn.request(
            "POST",
            endpoint.path,
            json.dumps(body).encode(),
            {
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{endpoint.hostname} HTTP {response.status}; retained reservation")
        return json.loads(response.read())
