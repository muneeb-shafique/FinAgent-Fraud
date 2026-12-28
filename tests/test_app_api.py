import json
import itertools

from fastapi.testclient import TestClient

from finagent.app import api
from finagent.mocks import mock_case, mock_report
from finagent.schemas import ValidationResult


def test_health_and_flagged_case_listing(monkeypatch):
    case = mock_case()
    monkeypatch.setattr(api, "get_flagged_cases", lambda limit: [case][:limit])
    monkeypatch.setattr(api, "_reviews", {})

    client = TestClient(api.app)

    assert client.get("/api/health").json()["status"] == "ok"
    response = client.get("/api/cases?limit=1")
    assert response.status_code == 200
    assert response.json()["cases"][0]["txn_id"] == case.txn_id
    assert response.json()["cases"][0]["review"]["status"] == "Pending Review"


def test_case_limit_is_validated():
    response = TestClient(api.app).get("/api/cases?limit=0")

    assert response.status_code == 422


def test_submitted_transaction_is_scored_and_available_as_a_case(monkeypatch):
    case = mock_case(txn_id=-1)
    monkeypatch.setattr(api, "_submitted_cases", {})
    monkeypatch.setattr(api, "_submitted_txn_ids", itertools.count(start=-1, step=-1))
    monkeypatch.setattr(api, "score_transaction", lambda transaction, txn_id: case)
    monkeypatch.setattr(api, "get_flagged_cases", lambda limit: [])

    client = TestClient(api.app)
    response = client.post("/api/transactions/score", json={
        "step": 120,
        "type": "TRANSFER",
        "amount": 1950000,
        "nameOrig": "C_ORIGIN",
        "nameDest": "C_DESTINATION",
    })

    assert response.status_code == 200
    assert response.json()["case"]["txn_id"] == -1
    assert response.json()["case"]["flagged"] is True
    assert client.get("/api/cases/-1").json()["txn_id"] == -1
    assert client.get("/api/cases?limit=1").json()["cases"][0]["txn_id"] == -1


def test_submitted_transaction_rejects_missing_or_unsupported_fields():
    response = TestClient(api.app).post("/api/transactions/score", json={
        "step": 120,
        "type": "UNKNOWN",
        "amount": -1,
        "nameOrig": "",
    })

    assert response.status_code == 422


def test_investigation_requires_flagged_case(monkeypatch):
    case = mock_case()
    case.flagged = False
    monkeypatch.setattr(api, "get_case", lambda txn_id: case)

    response = TestClient(api.app).post(f"/api/cases/{case.txn_id}/investigate")

    assert response.status_code == 403


def test_investigation_returns_draft_evidence_and_validation(monkeypatch):
    case = mock_case()
    report = mock_report(case)
    monkeypatch.setattr(api, "get_case", lambda txn_id: case)
    monkeypatch.setattr(api, "investigate", lambda selected: report)
    monkeypatch.setattr(
        api, "validate_report",
        lambda selected_report, selected_case: ValidationResult(
            passed=True, citation_accuracy=1.0,
        ),
    )
    monkeypatch.setattr(api, "get_report_tool_evidence", lambda selected_report: [])
    monkeypatch.setattr(api, "get_report_generation_mode", lambda selected_report: "llm:gemini")

    response = TestClient(api.app).post(f"/api/cases/{case.txn_id}/investigate")

    assert response.status_code == 200
    assert response.json()["report"]["txn_id"] == case.txn_id
    assert response.json()["validation"]["passed"] is True
    assert response.json()["generation_mode"] == "llm:gemini"
    assert "analyst review" in response.json()["markdown"].lower()


def test_investigation_report_pdf_export(monkeypatch):
    case = mock_case()
    report = mock_report(case)
    monkeypatch.setattr(api, "get_case", lambda txn_id: case)
    monkeypatch.setattr(api, "investigate", lambda selected: report)

    response = TestClient(api.app).get(f"/api/cases/{case.txn_id}/report.pdf")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.headers["content-disposition"].endswith(f'transaction-{case.txn_id}-draft.pdf"')
    assert response.content.startswith(b"%PDF")


def test_analyst_review_is_persisted(monkeypatch, tmp_path):
    case = mock_case()
    review_file = tmp_path / "analyst_reviews.json"
    monkeypatch.setattr(api, "get_case", lambda txn_id: case)
    monkeypatch.setattr(api, "_review_path", review_file)
    monkeypatch.setattr(api, "_reviews", {})

    response = TestClient(api.app).put(
        f"/api/cases/{case.txn_id}/review",
        json={"status": "Escalated STR", "note": "Analyst follow-up required."},
    )

    assert response.status_code == 200
    assert json.loads(review_file.read_text(encoding="utf-8")) == {
        str(case.txn_id): {
            "status": "Escalated STR",
            "note": "Analyst follow-up required.",
        }
    }
