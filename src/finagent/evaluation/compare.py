"""Compare cited investigation reports across evidence modes."""

from __future__ import annotations

import time

import pandas as pd

from ..agent.agent import _investigate_without_rag, investigate
from ..detector.predict import get_flagged_cases
from ..schemas import Finding, InvestigationReport
from ..validator.validate import validate_report

_RESULT_COLUMNS = [
    "txn_id",
    "report_type",
    "citation_accuracy",
    "validator_passed",
    "findings",
    "time_seconds",
]


def _shap_template(case) -> InvestigationReport:
    findings = [
        Finding(
            claim=(
                f"Feature {feature.feature} has value {feature.value:g} and signed SHAP "
                f"contribution {feature.shap:.4f}; this model contribution is not a "
                "standalone fraud finding."
            ),
            evidence_type="shap",
            evidence_ref=f"shap:{feature.feature}",
        )
        for feature in case.top_shap
    ]
    summary = (
        f"The strongest model clue was {case.top_shap[0].feature}; it influenced the screening signal "
        f"[shap:{case.top_shap[0].feature}]. This clue does not establish wrongdoing "
        f"[shap:{case.top_shap[0].feature}]."
        if case.top_shap else
        "No model explanation was available for this case."
    )
    return InvestigationReport(
        txn_id=case.txn_id,
        summary=summary,
        findings=findings,
        recommended_action="escalate_to_analyst",
    )


def _measure(case, report_type, create_report):
    started = time.perf_counter()
    report = create_report(case)
    validation = validate_report(report, case)
    return {
        "txn_id": case.txn_id,
        "report_type": report_type,
        "citation_accuracy": validation.citation_accuracy,
        "validator_passed": validation.passed,
        "findings": len(report.findings),
        "time_seconds": time.perf_counter() - started,
    }


def run_comparison(n_cases: int = 50) -> pd.DataFrame:
    """Return per-case metrics for RAG, SHAP-only, and no-RAG reports."""
    if isinstance(n_cases, bool) or not isinstance(n_cases, int) or n_cases <= 0:
        raise ValueError("n_cases must be a positive integer")

    cases = get_flagged_cases(n_cases)
    rows = []
    report_modes = (
        ("Agent + RAG", investigate),
        ("SHAP-only template", _shap_template),
        ("Agent without RAG", _investigate_without_rag),
    )
    for case in cases:
        for report_type, create_report in report_modes:
            rows.append(_measure(case, report_type, create_report))
    return pd.DataFrame(rows, columns=_RESULT_COLUMNS)
