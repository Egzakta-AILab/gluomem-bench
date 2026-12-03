import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha256
from threading import Event

import pytest

from gluomem_bench.optimization import campaign, metering

MESSAGES = [{"role": "user", "content": "fictional request content sentinel"}]
KEY = "synthetic-token-sentinel"
TEACHER = "teacher-test-snapshot"
RATES = metering.Rates(Decimal("1.5"), Decimal("2.5"), 100)
OUTPUT_TOKENS = 10
HOLD = 175


@pytest.fixture
def legacy_path(tmp_path):
    path = tmp_path / "shared.sqlite"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE calls(id INTEGER PRIMARY KEY, job TEXT, task TEXT, held INTEGER NOT NULL,"
            " actual INTEGER, prompt INTEGER, completion INTEGER)"
        )
    return path


def _receipt(role):
    if role == "teacher":
        return {
            "id": "response-1",
            "model": TEACHER,
            "status": "completed",
            "usage": {"input_tokens": 3, "output_tokens": 5},
            "output": [
                {"type": "reasoning"},
                {
                    "type": "message",
                    "content": [
                        {"type": "output_text", "text": "out"},
                        {"type": "output_text", "text": "put"},
                    ],
                },
            ],
        }
    return {
        "id": "generation-1",
        "model": metering.STUDENT,
        "usage": {"prompt_tokens": 3, "completion_tokens": 5, "cost": 0.0000191},
        "choices": [{"finish_reason": "stop", "message": {"content": "output"}}],
    }


def _model(role, ledger, client):
    return metering.MeteredModel(
        role=role,
        key=KEY,
        model=TEACHER if role == "teacher" else metering.STUDENT,
        rates=RATES,
        ledger=ledger,
        client=client,
    )


def test_direct_endpoints_account_for_receipt_or_ceiling_without_logging_content(legacy_path):
    ledger = metering.Ledger(legacy_path, "attribution", HOLD * 2, "manifest-digest")
    endpoints = {}

    for role in ("teacher", "student"):

        def client(url, body, key, role=role):
            assert key == KEY
            assert KEY not in json.dumps(body)
            endpoints[role] = (url, body)
            return _receipt(role)

        model = _model(role, ledger, client)
        with metering.trace_scope("writer.evaluate", case_id=role, candidate="prompt sentinel"):
            assert model(MESSAGES, max_output_tokens=OUTPUT_TOKENS) == "output"

    teacher_url, teacher_body = endpoints["teacher"]
    assert teacher_url == "https://api.openai.com/v1/responses"
    assert teacher_body["input"] == MESSAGES
    assert teacher_body["max_output_tokens"] == OUTPUT_TOKENS
    assert teacher_body["store"] is False
    student_url, student_body = endpoints["student"]
    assert student_url == "https://openrouter.ai/api/v1/chat/completions"
    assert student_body["messages"] == MESSAGES
    assert student_body["max_tokens"] == OUTPUT_TOKENS
    assert student_body["provider"]["data_collection"] == "deny"
    assert student_body["provider"]["max_price"] == {
        "prompt": 1.5,
        "completion": 2.5,
        "request": 0,
    }
    report = campaign.budget_report(legacy_path, "attribution")
    assert report["ledger_accounted_usd"] == 0.000037
    assert report["outstanding_holds_usd"] == 0
    teacher, student = report["run"]["teacher"], report["run"]["student"]
    assert teacher["accounting"] == ["rate_ceiling"]
    assert teacher["accounted_usd"] == 0.000017
    assert student["accounting"] == ["provider_receipt"]
    assert student["accounted_usd"] == 0.000020
    for stats in (teacher, student):
        assert (stats["requests"], stats["input_tokens"], stats["output_tokens"]) == (1, 3, 5)
        assert stats["received_p95_ms"] >= 0

    with sqlite3.connect(legacy_path) as db:
        rows = db.execute("SELECT * FROM optimization_usage ORDER BY id").fetchall()
        attributes = db.execute(
            "SELECT stage, case_id, candidate_hash FROM optimization_usage ORDER BY id"
        ).fetchall()
    stored = json.dumps([report, rows])
    assert KEY not in stored and MESSAGES[0]["content"] not in stored
    assert "prompt sentinel" not in stored
    expected_hash = sha256(b"prompt sentinel").hexdigest()
    assert attributes == [
        ("writer.evaluate", "teacher", expected_hash),
        ("writer.evaluate", "student", expected_hash),
    ]


def test_pending_concurrent_teacher_reservation_blocks_student_until_settlement(legacy_path):
    ledger = metering.Ledger(legacy_path, "concurrent", HOLD + 17, "fingerprint")
    dispatched, release = Event(), Event()

    def teacher_client(*args):
        dispatched.set()
        assert release.wait(10)
        return _receipt("teacher")

    student_calls = []

    def student_client(*args):
        student_calls.append(True)
        return _receipt("student")

    teacher = _model("teacher", ledger, teacher_client)
    student = _model("student", ledger, student_client)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(teacher, MESSAGES, max_output_tokens=OUTPUT_TOKENS)
        try:
            assert dispatched.wait(10)
            with pytest.raises(RuntimeError, match="Budget exhausted"):
                student(MESSAGES, max_output_tokens=OUTPUT_TOKENS)
            assert not student_calls
            report = campaign.budget_report(legacy_path, "concurrent")
            assert report["outstanding_holds_usd"] == HOLD / 1e6
            assert report["run"]["teacher"]["pending_usd"] == HOLD / 1e6
            assert report["run"]["teacher"]["received_p95_ms"] is None
        finally:
            release.set()
        assert result.result(timeout=10) == "output"

    assert student(MESSAGES, max_output_tokens=OUTPUT_TOKENS) == "output"
    assert len(student_calls) == 1


def test_existing_shared_ledger_pending_and_settled_usage_both_limit_optimization(legacy_path):
    with sqlite3.connect(legacy_path) as db:
        db.executemany(
            "INSERT INTO calls(job,task,held,actual) VALUES (?,?,?,?)",
            [
                ("legacy-settled", "write", metering.SHARED_LIMIT, metering.SHARED_LIMIT - HOLD),
                ("legacy-pending", "read", 1, None),
            ],
        )
    ledger = metering.Ledger(legacy_path, "small-run", HOLD * 2, "fingerprint")
    report = campaign.budget_report(legacy_path, "small-run")
    assert report["prior_allowance_usd"] == 2
    assert report["available_usd"] == pytest.approx((HOLD - 1) / 1e6)
    assert report["run"] == {}

    def client(*args):
        pytest.fail("reservation failed but provider was called")

    with pytest.raises(RuntimeError, match="Budget exhausted"):
        _model("teacher", ledger, client)(MESSAGES, max_output_tokens=OUTPUT_TOKENS)


@pytest.mark.parametrize("fault", ["socket", "malformed-usage", "partial", "overage"])
def test_failed_responses_make_one_dispatch_and_preserve_accounting(legacy_path, fault):
    ledger = metering.Ledger(legacy_path, "failed", HOLD * 2, "fingerprint")
    dispatched = []

    def client(*args):
        dispatched.append(True)
        data = _receipt("student")
        if fault == "socket":
            raise ConnectionError("synthetic disconnect")
        if fault == "malformed-usage":
            data["usage"]["prompt_tokens"] = -1
        if fault == "partial":
            data["choices"][0]["finish_reason"] = "length"
        if fault == "overage":
            data["usage"]["cost"] = 0.000176
        return data

    expected = {
        "socket": (ConnectionError, "disconnect"),
        "malformed-usage": (ValueError, "token count"),
        "partial": (ValueError, "Incomplete"),
        "overage": (RuntimeError, "exceeded configured ceiling"),
    }
    error, message = expected[fault]
    with pytest.raises(error, match=message):
        _model("student", ledger, client)(MESSAGES, max_output_tokens=OUTPUT_TOKENS)

    assert len(dispatched) == 1
    report = campaign.budget_report(legacy_path, "failed")["run"]["student"]
    assert report["requests"] == 1
    if fault in {"socket", "malformed-usage"}:
        assert report["accounted_usd"] == 0
        assert report["pending_usd"] == HOLD / 1e6
    else:
        assert report["accounted_usd"] == (176 if fault == "overage" else 20) / 1e6
        assert report["pending_usd"] == 0


def test_post_json_uses_a_single_request_and_sanitizes_non_success(monkeypatch):
    requests = []

    class Response:
        status = 429

        def read(self):
            pytest.fail("HTTP error body may contain provider request data")

    class Connection:
        def __init__(self, hostname, *, timeout):
            assert hostname == "api.openai.com"
            assert timeout > 0

        def request(self, *args):
            requests.append(args)

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(metering, "HTTPSConnection", Connection)
    with pytest.raises(RuntimeError, match="api.openai.com HTTP 429") as exc:
        metering.post_json("https://api.openai.com/v1/responses", {"input": MESSAGES}, KEY)

    assert KEY not in str(exc.value)
    assert MESSAGES[0]["content"] not in str(exc.value)
    (request,) = requests
    method, path, body, headers = request
    assert (method, path) == ("POST", "/v1/responses")
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert json.loads(body) == {"input": MESSAGES}
