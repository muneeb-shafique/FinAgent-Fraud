from __future__ import annotations

from finagent.mocks import mock_case
from finagent.schemas import Finding, InvestigationReport
from finagent.validator import validate


def _report(findings):
    return InvestigationReport(
        txn_id=1,
        summary="The amount clue influenced the screening signal [shap:amount].",
        findings=findings,
        recommended_action="escalate_to_analyst",
    )


def test_validate_report_accepts_case_shap_citation(monkeypatch):
    monkeypatch.setattr(validate, "get_report_tool_evidence", lambda report: [])
    report = _report([Finding(
        claim="The amount feature contributed to the detector score.",
        evidence_type="shap",
        evidence_ref="shap:amount",
    )])

    result = validate.validate_report(report, mock_case())

    assert result.passed
    assert result.citation_accuracy == 1.0
    assert result.issues == []


def test_validate_report_rejects_summary_without_supported_reference(monkeypatch):
    monkeypatch.setattr(validate, "get_report_tool_evidence", lambda report: [])
    report = _report([Finding(
        claim="The amount feature contributed to the detector score.",
        evidence_type="shap",
        evidence_ref="shap:amount",
    )])
    report.summary = "This case was flagged because the activity was suspicious."

    result = validate.validate_report(report, mock_case())

    assert not result.passed
    assert any("Summary sentence 1 has no evidence reference" in issue for issue in result.issues)


def test_validate_report_rejects_tool_reference_not_collected(monkeypatch):
    monkeypatch.setattr(validate, "get_report_tool_evidence", lambda report: [])
    report = _report([Finding(
        claim="A graph pattern was observed.",
        evidence_type="graph",
        evidence_ref="graph:C_MOCK_2",
    )])

    result = validate.validate_report(report, mock_case())

    assert not result.passed
    assert result.citation_accuracy == 0.5
    assert any("not collected" in issue for issue in result.issues)


def test_validate_report_checks_document_quote_against_retrieval_and_index(monkeypatch):
    evidence = [{
        "tool": "get_document_and_rule_evidence",
        "documents": [{
            "source": "SBP AML Regulations | 2021 | Regulation 5",
            "page": 12,
            "text": "The bank must verify customer identity before onboarding.",
        }],
        "rules": [],
    }]
    monkeypatch.setattr(validate, "get_report_tool_evidence", lambda report: evidence)
    from finagent.rag import verify
    monkeypatch.setattr(verify, "verify_quote", lambda source, page, quote: (
        source == "SBP AML Regulations | 2021 | Regulation 5"
        and page == 12 and quote == "verify customer identity"
    ))
    report = _report([Finding(
        claim='The document says "verify customer identity".',
        evidence_type="document",
        evidence_ref="doc:SBP AML Regulations | 2021 | Regulation 5 p.12",
    )])

    result = validate.validate_report(report, mock_case())

    assert result.passed
    assert result.citation_accuracy == 1.0


def test_validate_report_flags_unverified_document_quote(monkeypatch):
    evidence = [{
        "tool": "get_document_and_rule_evidence",
        "documents": [{"source": "Manual", "page": 7, "text": "Relevant passage."}],
        "rules": [],
    }]
    monkeypatch.setattr(validate, "get_report_tool_evidence", lambda report: evidence)
    from finagent.rag import verify
    monkeypatch.setattr(verify, "verify_quote", lambda source, page, quote: False)
    report = _report([Finding(
        claim='The manual states "this phrase is invented".',
        evidence_type="document",
        evidence_ref="doc:Manual p.7",
    )])

    result = validate.validate_report(report, mock_case())

    assert not result.passed
    assert result.citation_accuracy == 0.5
    assert any("quote" in issue for issue in result.issues)
