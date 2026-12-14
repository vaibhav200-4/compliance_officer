from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize(
    ("status", "rendered_message", "result_ready"),
    [
        ("COMPLETED", "success", True),
        ("COMPLETED_WITH_FAILURES", "warning", True),
        ("PARTIAL", "warning", True),
        ("FAILED", "error", True),
        ("FAILED", "error", False),
    ],
)
def test_frontend_terminal_status_and_result_availability(monkeypatch, status, rendered_message, result_ready):
    payload = {"overall_score": None if status == "FAILED" else 75.0, "all_groups": []}
    message = f"Test outcome {status}"
    job = {"status": status, "message": message, "result_ready": result_ready, "report_ready": False}
    calls = []

    def get(url, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append(endpoint)
        assert endpoint in {"status", "result"}
        return SimpleNamespace(
            status_code=200, json=lambda: job if endpoint == "status" else payload,
            raise_for_status=lambda: None,
        )

    monkeypatch.setattr(requests, "get", get)
    application = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "frontend" / "app.py"))
    application.session_state["job_id"] = "offline-job"
    application.session_state["job_status"] = "RUNNING"
    application.run(timeout=20)

    assert not application.exception
    assert [notice.value for notice in getattr(application, rendered_message)] == [message]
    assert application.session_state["job_status"] == status
    assert application.session_state["result_data"] == (payload if result_ready else None)
    assert calls == (["status", "result"] if result_ready else ["status"])
