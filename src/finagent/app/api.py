"""FastAPI service and static frontend for FinAgent-Fraud."""

from __future__ import annotations

import sys
import json
import itertools
import io
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

SRC_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = SRC_DIR.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finagent.agent.agent import (
    get_report_generation_mode,
    get_report_tool_evidence,
    investigate,
)
from finagent.agent.report import to_markdown
from finagent.detector.predict import get_case, get_flagged_cases, score_transaction
from finagent.schemas import DetectorOutput
from finagent.validator.validate import validate_report

app = FastAPI(title="FinAgent-Fraud API", version="1.0.0")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
_review_path = ROOT_DIR / "outputs" / "cache" / "analyst_reviews.json"


def _read_reviews() -> dict[int, dict[str, Any]]:
    try:
        raw = json.loads(_review_path.read_text(encoding="utf-8"))
        return {int(key): value for key, value in raw.items()}
    except (OSError, ValueError, TypeError):
        return {}


_reviews = _read_reviews()
_submitted_cases: dict[int, DetectorOutput] = {}
_submitted_txn_ids = itertools.count(start=-1, step=-1)


class ReviewUpdate(BaseModel):
    status: str = Field(pattern="^(Approved|Dismissed|Escalated STR)$")
    note: str = Field(default="", max_length=2000)


class TransactionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    step: int = Field(ge=0)
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(ge=0, allow_inf_nan=False)
    nameOrig: str = Field(min_length=1, max_length=100)
    nameDest: str = Field(min_length=1, max_length=100)


def _case_dict(case: DetectorOutput) -> dict[str, Any]:
    data = case.model_dump(mode="json")
    data["review"] = _reviews.get(case.txn_id, {"status": "Pending Review", "note": ""})
    return data


def _load_case(txn_id: int) -> DetectorOutput:
    if txn_id in _submitted_cases:
        return _submitted_cases[txn_id]
    if txn_id < 0:
        raise HTTPException(status_code=404, detail=f"Transaction {txn_id} not found")
    try:
        case = get_case(txn_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Detector unavailable: {type(exc).__name__}: {exc}") from exc
    if not case.flagged:
        raise HTTPException(status_code=403, detail="Investigation is available only for detector-flagged cases")
    return case


def _get_case(txn_id: int) -> DetectorOutput:
    if txn_id in _submitted_cases:
        return _submitted_cases[txn_id]
    if txn_id < 0:
        raise KeyError(f"Transaction {txn_id} not found")
    return get_case(txn_id)


@app.get("/")
def index() -> FileResponse:
    """Serve the dashboard page."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "FinAgent-Fraud"}


@app.get("/api/cases")
def cases(limit: int = 50) -> dict[str, Any]:
    """Return scored, flagged detector cases."""
    if not 1 <= limit <= 500:
        raise HTTPException(status_code=422, detail="limit must be from 1 to 500")
    try:
        values = get_flagged_cases(limit)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Detector unavailable: {type(exc).__name__}: {exc}") from exc
    values.extend(case for case in _submitted_cases.values() if case.flagged)
    values.sort(key=lambda case: case.score, reverse=True)
    values = values[:limit]
    return {"cases": [_case_dict(case) for case in values], "count": len(values)}


@app.post("/api/transactions/score")
def score_submitted_transaction(transaction: TransactionInput) -> dict[str, Any]:
    """Score one submitted transaction and retain it for this app process."""
    txn_id = next(_submitted_txn_ids)
    try:
        case = score_transaction(transaction.model_dump(), txn_id)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Transaction scoring failed: {type(exc).__name__}: {exc}",
        ) from exc
    _submitted_cases[txn_id] = case
    return {"case": _case_dict(case)}


@app.get("/api/cases/{txn_id}")
def case_detail(txn_id: int) -> dict[str, Any]:
    try:
        return _case_dict(_get_case(txn_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Detector unavailable: {type(exc).__name__}: {exc}") from exc


@app.post("/api/cases/{txn_id}/investigate")
def investigate_case(txn_id: int) -> dict[str, Any]:
    """Gather tool evidence, draft an STR style report, and validate citations."""
    case = _load_case(txn_id)
    try:
        report = investigate(case)
        validation = validate_report(report, case)
        return {
            "report": report.model_dump(mode="json"),
            "markdown": to_markdown(report),
            "validation": validation.model_dump(mode="json"),
            "evidence": get_report_tool_evidence(report),
            "generation_mode": get_report_generation_mode(report),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Investigation failed: {type(exc).__name__}: {exc}") from exc


@app.get("/api/cases/{txn_id}/report.md")
def report_markdown(txn_id: int) -> PlainTextResponse:
    case = _load_case(txn_id)
    try:
        report = investigate(case)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Investigation failed: {type(exc).__name__}: {exc}") from exc
    return PlainTextResponse(to_markdown(report), media_type="text/markdown", headers={
        "Content-Disposition": f'attachment; filename="transaction-{txn_id}-draft.md"'
    })


@app.get("/api/cases/{txn_id}/report.pdf")
def report_pdf(txn_id: int) -> Response:
    """Download the investigation draft as a readable PDF."""
    case = _load_case(txn_id)
    try:
        report = investigate(case)
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

        buffer = io.BytesIO()
        document = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=18 * mm,
            leftMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm,
            title=f"Investigation draft - transaction {txn_id}",
        )
        styles = getSampleStyleSheet()
        story = [
            Paragraph(f"Investigation draft - transaction {txn_id}", styles["Title"]),
            Spacer(1, 5 * mm),
            Paragraph("Summary", styles["Heading2"]),
            Paragraph(report.summary, styles["BodyText"]),
            Spacer(1, 4 * mm),
            Paragraph("Findings and sources", styles["Heading2"]),
        ]
        for finding in report.findings:
            story.append(Paragraph(
                f"{finding.claim} [{finding.evidence_ref}]",
                styles["BodyText"],
            ))
            story.append(Spacer(1, 2 * mm))
        story.extend([
            Spacer(1, 3 * mm),
            Paragraph("Recommended action", styles["Heading2"]),
            Paragraph(action_label(report.recommended_action), styles["BodyText"]),
            Spacer(1, 4 * mm),
            Paragraph(
                "<b>For analyst review.</b> This draft does not determine whether fraud occurred.",
                styles["BodyText"],
            ),
        ])
        document.build(story)
        pdf = buffer.getvalue()
        buffer.close()
        return Response(
            content=pdf,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="transaction-{txn_id}-draft.pdf"'
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"PDF export failed: {type(exc).__name__}: {exc}") from exc


def action_label(action: str) -> str:
    return {
        "escalate_to_analyst": "Please review this case",
        "monitor": "Continue monitoring",
        "no_action": "No further action suggested",
    }.get(action, "Please review this case")


@app.get("/api/cases/{txn_id}/report.json")
def report_json(txn_id: int) -> JSONResponse:
    case = _load_case(txn_id)
    try:
        report = investigate(case)
        return JSONResponse(report.model_dump(mode="json"), headers={
            "Content-Disposition": f'attachment; filename="transaction-{txn_id}-draft.json"'
        })
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Investigation failed: {type(exc).__name__}: {exc}") from exc


@app.put("/api/cases/{txn_id}/review")
def update_review(txn_id: int, update: ReviewUpdate) -> dict[str, Any]:
    try:
        _get_case(txn_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Detector unavailable: {type(exc).__name__}: {exc}") from exc
    review = update.model_dump()
    _reviews[txn_id] = review
    _review_path.parent.mkdir(parents=True, exist_ok=True)
    _review_path.write_text(json.dumps(_reviews, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"txn_id": txn_id, "review": review}
