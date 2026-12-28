import pytest

from finagent.agent.report import to_markdown
from finagent.evaluation import compare
from finagent.mocks import mock_case, mock_report


def test_run_comparison_returns_three_measured_report_modes(monkeypatch):
    case = mock_case()
    monkeypatch.setattr(compare, "get_flagged_cases", lambda n: [case])
    monkeypatch.setattr(compare, "investigate", mock_report)
    monkeypatch.setattr(compare, "_investigate_without_rag", mock_report)

    results = compare.run_comparison(1)

    assert results["report_type"].tolist() == [
        "Agent + RAG",
        "SHAP-only template",
        "Agent without RAG",
    ]
    assert results["txn_id"].tolist() == [case.txn_id] * 3
    assert results["validator_passed"].tolist() == [True] * 3
    assert results["citation_accuracy"].tolist() == [1.0] * 3
    assert (results["time_seconds"] >= 0).all()


def test_shap_template_contains_only_case_shap_evidence():
    case = mock_case()

    report = compare._shap_template(case)

    assert len(report.findings) == len(case.top_shap)
    assert all(f.evidence_ref.startswith("shap:") for f in report.findings)
    assert "not a standalone fraud finding" in to_markdown(report)


@pytest.mark.parametrize("n_cases", [0, -1, True, 1.5])
def test_run_comparison_rejects_invalid_case_count(n_cases):
    with pytest.raises(ValueError, match="positive integer"):
        compare.run_comparison(n_cases)
