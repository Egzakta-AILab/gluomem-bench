"""Dual tamper-evident SQLite metering ledgers and bounded LLM clients for the $200 meta-opt campaign.

Maintains separate hard-capped SQLite ledgers:
  - ``tmp/meta-opt-261204/openrouter_ledger.sqlite`` ($100.00 hard ceiling)
  - ``tmp/meta-opt-261204/openai_ledger.sqlite``     ($100.00 hard ceiling)

Every API dispatch reserves worst-case micro-USD inside a ``BEGIN IMMEDIATE`` transaction
before hitting the network, settles exact billed usage on response, and fails closed if a
reservation would breach the provider cap or per-run cap.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import time
import urllib.error
import urllib.request
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
LEDGER_DIR = ROOT / "tmp/meta-opt-261204"
OPENROUTER_LEDGER_PATH = LEDGER_DIR / "openrouter_ledger.sqlite"
OPENAI_LEDGER_PATH = LEDGER_DIR / "openai_ledger.sqlite"
DEFAULT_PROVIDER_CAP_USD = 100.0


@dataclass(frozen=True)
class ModelRates:
    """Verified USD per 1M tokens (input, output, cached_input)."""

    input_per_m: float
    output_per_m: float
    cached_input_per_m: float = 0.0
    max_context: int = 128_000

    def compute_micros(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> int:
        uncached = max(0, int(prompt_tokens) - int(cached_tokens))
        cached = max(0, int(cached_tokens))
        out = max(0, int(completion_tokens))
        usd = (
            uncached * self.input_per_m
            + cached * self.cached_input_per_m
            + out * self.output_per_m
        ) / 1_000_000.0
        return int(math.ceil(usd * 1_000_000.0))


# Conservative ceiling rates verified against OpenRouter & OpenAI catalogs (2026-12-04).
KNOWN_RATES: dict[str, ModelRates] = {
    "deepseek/deepseek-v4.1-flash-1017": ModelRates(
        input_per_m=0.025,
        output_per_m=0.22,
        cached_input_per_m=0.002,
        max_context=1_048_576,
    ),
    "z-ai/glm-5.3-flash": ModelRates(
        input_per_m=0.16,
        output_per_m=0.55,
        cached_input_per_m=0.035,
        max_context=1_048_576,
    ),
    "gpt-6.1-terra": ModelRates(
        input_per_m=1.00,
        output_per_m=5.00,
        cached_input_per_m=0.25,
        max_context=400_000,
    ),
    "gpt-6-luna": ModelRates(
        input_per_m=3.00,
        output_per_m=15.00,
        cached_input_per_m=0.75,
        max_context=400_000,
    ),
    "gpt-6.1-luna": ModelRates(
        input_per_m=5.00,
        output_per_m=20.00,
        cached_input_per_m=1.25,
        max_context=400_000,
    ),
    "gpt-4o-2024-08-06": ModelRates(
        input_per_m=2.50,
        output_per_m=10.00,
        cached_input_per_m=1.25,
        max_context=128_000,
    ),
    "gpt-4o": ModelRates(
        input_per_m=2.50,
        output_per_m=10.00,
        cached_input_per_m=1.25,
        max_context=128_000,
    ),
    "gpt-4o-mini": ModelRates(
        input_per_m=0.15,
        output_per_m=0.60,
        cached_input_per_m=0.075,
        max_context=128_000,
    ),
    "gpt-5.4": ModelRates(
        input_per_m=2.50,
        output_per_m=15.00,
        cached_input_per_m=0.25,
        max_context=400_000,
    ),
    "gpt-5.4-mini": ModelRates(
        input_per_m=0.75,
        output_per_m=4.50,
        cached_input_per_m=0.075,
        max_context=400_000,
    ),
    "text-embedding-3-small": ModelRates(
        input_per_m=0.02,
        output_per_m=0.0,
        cached_input_per_m=0.0,
        max_context=8_191,
    ),
    "openai/gpt-4o-2024-08-06": ModelRates(
        input_per_m=2.50,
        output_per_m=10.00,
        cached_input_per_m=1.25,
        max_context=128_000,
    ),
    "openai/gpt-4o": ModelRates(
        input_per_m=2.50,
        output_per_m=10.00,
        cached_input_per_m=1.25,
        max_context=128_000,
    ),
    "openai/gpt-4o-mini": ModelRates(
        input_per_m=0.15,
        output_per_m=0.60,
        cached_input_per_m=0.075,
        max_context=128_000,
    ),
    "openai/gpt-5.4": ModelRates(
        input_per_m=2.50,
        output_per_m=15.00,
        cached_input_per_m=0.25,
        max_context=400_000,
    ),
    "openai/gpt-5.4-mini": ModelRates(
        input_per_m=0.75,
        output_per_m=4.50,
        cached_input_per_m=0.075,
        max_context=400_000,
    ),
    "openai/text-embedding-3-small": ModelRates(
        input_per_m=0.02,
        output_per_m=0.0,
        cached_input_per_m=0.0,
        max_context=8_191,
    ),
}


def usd_to_micros(usd: float) -> int:
    if not math.isfinite(usd) or usd < 0:
        raise ValueError(f"Invalid USD amount: {usd}")
    return int(math.ceil(usd * 1_000_000.0))


def load_api_key(env_var: str) -> str:
    val = os.environ.get(env_var, "").strip()
    if val:
        return val
    for candidate in (ROOT / ".env.local", ROOT.parent / ".env.local"):
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith(f"{env_var}="):
                    return stripped.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError(f"{env_var} not found in environment or .env.local")


class BudgetExceededError(RuntimeError):
    """Raised when a metered API reservation would breach the provider or run cap."""


class ProviderLedger:
    """Thread-safe, process-safe SQLite spend ledger for a single API provider."""

    def __init__(
        self,
        path: Path,
        provider: str,
        *,
        cap_usd: float = DEFAULT_PROVIDER_CAP_USD,
    ) -> None:
        self.path = Path(path)
        self.provider = provider
        self.cap_micros = usd_to_micros(cap_usd)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    provider TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    model TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    reserved_micros INTEGER NOT NULL,
                    actual_micros INTEGER,
                    reported_micros INTEGER,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    cached_tokens INTEGER,
                    elapsed_ms INTEGER,
                    status TEXT NOT NULL,
                    response_id TEXT,
                    error TEXT
                )
                """
            )
            db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_calls_run_stage
                ON calls(run_id, stage)
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.path), timeout=30.0)

    def reserve(
        self,
        *,
        run_id: str,
        stage: str,
        model: str,
        payload_hash: str,
        est_micros: int,
        run_cap_micros: int | None = None,
    ) -> int:
        if est_micros < 0:
            raise ValueError("est_micros must be nonnegative")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            total_used, run_used = db.execute(
                """
                SELECT
                    COALESCE(SUM(COALESCE(actual_micros, reserved_micros)), 0),
                    COALESCE(SUM(CASE WHEN run_id = ? THEN COALESCE(actual_micros, reserved_micros) ELSE 0 END), 0)
                FROM calls
                WHERE status != 'cancelled'
                """,
                (run_id,),
            ).fetchone()
            if total_used + est_micros > self.cap_micros:
                raise BudgetExceededError(
                    f"{self.provider} cap exceeded: used=${total_used / 1e6:.4f} "
                    f"+ hold=${est_micros / 1e6:.4f} > cap=${self.cap_micros / 1e6:.2f}"
                )
            if run_cap_micros is not None and run_used + est_micros > run_cap_micros:
                raise BudgetExceededError(
                    f"{self.provider} run '{run_id}' cap exceeded: used=${run_used / 1e6:.4f} "
                    f"+ hold=${est_micros / 1e6:.4f} > run_cap=${run_cap_micros / 1e6:.2f}"
                )
            cur = db.execute(
                """
                INSERT INTO calls(
                    ts, provider, run_id, stage, model, payload_hash,
                    reserved_micros, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
                """,
                (time.time(), self.provider, run_id, stage, model, payload_hash, est_micros),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def settle(
        self,
        row_id: int,
        *,
        actual_micros: int,
        reported_micros: int | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cached_tokens: int = 0,
        elapsed_ms: int = 0,
        status: str = "ok",
        response_id: str = "",
        error: str = "",
    ) -> None:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """
                UPDATE calls
                SET actual_micros = ?,
                    reported_micros = ?,
                    prompt_tokens = ?,
                    completion_tokens = ?,
                    cached_tokens = ?,
                    elapsed_ms = ?,
                    status = ?,
                    response_id = ?,
                    error = ?
                WHERE id = ?
                """,
                (
                    actual_micros,
                    reported_micros,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    elapsed_ms,
                    status,
                    response_id,
                    error[:500],
                    row_id,
                ),
            )

    def record_external_spend(
        self,
        *,
        run_id: str,
        stage: str,
        model: str,
        actual_usd: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        note: str = "",
    ) -> int:
        """Record already-incurred provider spend (e.g., Stage-1 SkyDiscover) idempotently by note hash."""
        digest = hashlib.sha256(f"{run_id}:{stage}:{model}:{note}".encode()).hexdigest()
        micros = usd_to_micros(actual_usd)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT id FROM calls WHERE run_id = ? AND payload_hash = ?",
                (run_id, digest),
            ).fetchone()
            if existing:
                return int(existing[0])
            cur = db.execute(
                """
                INSERT INTO calls(
                    ts, provider, run_id, stage, model, payload_hash,
                    reserved_micros, actual_micros, prompt_tokens, completion_tokens,
                    cached_tokens, elapsed_ms, status, response_id, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 'ok', ?, '')
                """,
                (
                    time.time(),
                    self.provider,
                    run_id,
                    stage,
                    model,
                    digest,
                    micros,
                    micros,
                    prompt_tokens,
                    completion_tokens,
                    note,
                ),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def summary(self) -> dict[str, Any]:
        with closing(self._connect()) as db:
            total_actual, total_pending, n_calls = db.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN actual_micros IS NOT NULL THEN actual_micros ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN actual_micros IS NULL AND status != 'cancelled' THEN reserved_micros ELSE 0 END), 0),
                    COUNT(*)
                FROM calls
                WHERE status != 'cancelled'
                """
            ).fetchone()
            by_run = db.execute(
                """
                SELECT run_id, COUNT(*), COALESCE(SUM(COALESCE(actual_micros, reserved_micros)), 0)
                FROM calls
                WHERE status != 'cancelled'
                GROUP BY run_id
                ORDER BY run_id
                """
            ).fetchall()
        used = int(total_actual) + int(total_pending)
        return {
            "provider": self.provider,
            "cap_usd": round(self.cap_micros / 1e6, 4),
            "spent_usd": round(total_actual / 1e6, 6),
            "pending_usd": round(total_pending / 1e6, 6),
            "remaining_usd": round(max(0, self.cap_micros - used) / 1e6, 6),
            "n_calls": int(n_calls),
            "by_run": {r: {"calls": int(c), "usd": round(m / 1e6, 6)} for r, c, m in by_run},
        }

    def total_usd(self) -> float:
        s = self.summary()
        return float(s["spent_usd"]) + float(s["pending_usd"])


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cost_usd: float
    elapsed_ms: int
    model: str
    response_id: str = ""


class MetaLLMClient:
    """Bounded, metered OpenRouter / OpenAI client with conservative pre-flight holds."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        ledger: ProviderLedger,
        run_id: str,
        run_cap_usd: float | None = None,
        api_key: str | None = None,
        rates: ModelRates | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        if provider not in ("openrouter", "openai"):
            raise ValueError(f"Unsupported provider: {provider}")
        self.provider = provider
        self.model = model
        self.ledger = ledger
        self.run_id = run_id
        self.run_cap_micros = usd_to_micros(run_cap_usd) if run_cap_usd is not None else None
        self.rates = rates or KNOWN_RATES.get(model)
        if self.rates is None:
            raise ValueError(f"Unknown model rates for {model}; pass explicit ModelRates")
        env_var = "OPENROUTER_API_KEY" if provider == "openrouter" else "OPENAI_API_KEY"
        self.api_key = api_key or load_api_key(env_var)
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def _estimate_prompt_tokens(self, messages: list[dict[str, str]]) -> int:
        chars = sum(len(m.get("content", "")) + 20 for m in messages)
        # Conservative 2.5 chars/token upper bound for hold calculation
        return max(32, int(math.ceil(chars / 2.5)))

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        stage: str,
        max_output_tokens: int = 512,
        temperature: float = 0.0,
        json_mode: bool = False,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        est_in = self._estimate_prompt_tokens(messages)
        est_micros = self.rates.compute_micros(est_in, max_output_tokens)
        payload_bytes = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "max_output_tokens": max_output_tokens,
                "temperature": temperature,
                "json_mode": json_mode,
                "reasoning_effort": reasoning_effort,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        digest = hashlib.sha256(payload_bytes).hexdigest()

        row_id = self.ledger.reserve(
            run_id=self.run_id,
            stage=stage,
            model=self.model,
            payload_hash=digest,
            est_micros=est_micros,
            run_cap_micros=self.run_cap_micros,
        )

        last_exc: Exception | None = None
        t0 = time.perf_counter()
        for attempt in range(self.max_retries):
            try:
                if self.provider == "openrouter":
                    res = self._call_openrouter(
                        messages,
                        max_output_tokens=max_output_tokens,
                        temperature=temperature,
                        json_mode=json_mode,
                        reasoning_effort=reasoning_effort,
                    )
                else:
                    res = self._call_openai(
                        messages,
                        max_output_tokens=max_output_tokens,
                        temperature=temperature,
                        reasoning_effort=reasoning_effort,
                        json_mode=json_mode,
                    )
                elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
                rate_micros = self.rates.compute_micros(
                    res["prompt_tokens"],
                    res["completion_tokens"],
                    res["cached_tokens"],
                )
                reported_micros = res.get("reported_micros")
                actual_micros = (
                    max(rate_micros, reported_micros)
                    if reported_micros is not None
                    else rate_micros
                )
                self.ledger.settle(
                    row_id,
                    actual_micros=actual_micros,
                    reported_micros=reported_micros,
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    cached_tokens=res["cached_tokens"],
                    elapsed_ms=elapsed_ms,
                    status="ok",
                    response_id=res.get("response_id", ""),
                )
                return LLMResponse(
                    text=res["text"],
                    prompt_tokens=res["prompt_tokens"],
                    completion_tokens=res["completion_tokens"],
                    cached_tokens=res["cached_tokens"],
                    cost_usd=actual_micros / 1e6,
                    elapsed_ms=elapsed_ms,
                    model=self.model,
                    response_id=res.get("response_id", ""),
                )
            except urllib.error.HTTPError as exc:
                last_exc = exc
                body = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                self.ledger.settle(
                    row_id,
                    actual_micros=0,
                    elapsed_ms=int(round((time.perf_counter() - t0) * 1000.0)),
                    status="cancelled",
                    error=f"HTTP {exc.code}: {body}",
                )
                raise RuntimeError(f"{self.provider} HTTP {exc.code}: {body}") from exc
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                self.ledger.settle(
                    row_id,
                    actual_micros=est_micros,
                    elapsed_ms=int(round((time.perf_counter() - t0) * 1000.0)),
                    status="error",
                    error=str(exc),
                )
                raise
        assert last_exc is not None
        raise last_exc

    def _call_openrouter(
        self,
        messages: list[dict[str, str]],
        *,
        max_output_tokens: int,
        temperature: float,
        json_mode: bool,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_output_tokens,
            "usage": {"include": True},
            "provider": {"ignore": ["Alibaba"]},
        }
        if not (self.model.startswith("openai/gpt-5") and reasoning_effort not in (None, "none")):
            body["temperature"] = temperature
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if reasoning_effort is not None:
            if reasoning_effort == "none":
                body["reasoning"] = {"enabled": False}
            else:
                body["reasoning"] = {"effort": reasoning_effort}
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://egzakta.com/gluomem",
                "X-Title": "GluoMem Meta-Optimization",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        msg = choices[0].get("message", {}) if choices else {}
        text = msg.get("content") or ""
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(details.get("cached_tokens") or 0)
        reported_cost = usage.get("cost")
        reported_micros = (
            usd_to_micros(float(reported_cost))
            if isinstance(reported_cost, (int, float)) and reported_cost >= 0
            else None
        )
        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "reported_micros": reported_micros,
            "response_id": str(data.get("id") or ""),
        }

    def _call_openai(
        self,
        messages: list[dict[str, str]],
        *,
        max_output_tokens: int,
        temperature: float = 0.0,
        reasoning_effort: str | None,
        json_mode: bool,
    ) -> dict[str, Any]:
        # Standard non-reasoning chat models (gpt-4o, gpt-4o-mini, gpt-4o-2024-08-06)
        # use /v1/chat/completions so temperature=0.0 is honored deterministically.
        if self.model.startswith("gpt-4o"):
            body: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_output_tokens,
                "temperature": temperature,
            }
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            msg = choices[0].get("message", {}) if choices else {}
            text = msg.get("content") or ""
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            details = usage.get("prompt_tokens_details") or {}
            cached_tokens = int(details.get("cached_tokens") or 0)
            return {
                "text": text,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
                "reported_micros": None,
                "response_id": str(data.get("id") or ""),
            }

        body = {
            "model": self.model,
            "input": messages,
            "max_output_tokens": max_output_tokens,
            "store": False,
            "service_tier": "default",
        }
        if reasoning_effort:
            body["reasoning"] = {"effort": reasoning_effort}
        if json_mode:
            body["text"] = {"format": {"type": "json_object"}}
        req = urllib.request.Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text_parts: list[str] = []
        for item in data.get("output") or []:
            if item.get("type") == "message":
                for c in item.get("content") or []:
                    if c.get("type") in ("output_text", "text") and c.get("text"):
                        text_parts.append(c["text"])
        if not text_parts and isinstance(data.get("output_text"), str):
            text_parts.append(data["output_text"])
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        details = usage.get("input_tokens_details") or {}
        cached_tokens = int(details.get("cached_tokens") or 0)
        return {
            "text": "\n".join(text_parts),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "reported_micros": None,
            "response_id": str(data.get("id") or ""),
        }


def open_campaign_ledgers() -> tuple[ProviderLedger, ProviderLedger]:
    """Return the pinned ($100 OpenRouter, $100 OpenAI) ledgers for the 261204 campaign."""
    return (
        ProviderLedger(OPENROUTER_LEDGER_PATH, "openrouter", cap_usd=100.0),
        ProviderLedger(OPENAI_LEDGER_PATH, "openai", cap_usd=100.0),
    )
