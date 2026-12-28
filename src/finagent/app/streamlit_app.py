"""Streamlit workspace for reviewing detector-flagged transactions."""

import sys
from pathlib import Path
from typing import Any

import streamlit as st

# Support direct execution from a source checkout without an editable install.
SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finagent.agent.report import to_markdown


def _load_cases() -> tuple[list[Any], str | None]:
    """Load detector cases, falling back to one clearly labeled mock case."""
    try:
        from finagent.detector.predict import get_flagged_cases

        return get_flagged_cases(50), None
    except Exception as exc:
        from finagent.mocks import mock_case

        return [mock_case()], f"Detector unavailable; showing mock data ({type(exc).__name__})."


def _investigate(case: Any) -> tuple[Any, Any | None, bool, str | None]:
    """Run the investigation and validator, or return a mock report on failure."""
    try:
        from finagent.agent.agent import investigate
        report = investigate(case)
    except Exception as exc:
        from finagent.mocks import mock_report

        return (
            mock_report(case),
            None,
            True,
            f"Investigation unavailable; showing a mock report ({type(exc).__name__}).",
        )

    try:
        from finagent.validator.validate import validate_report

        return report, validate_report(report, case), False, None
    except Exception as exc:
        return (
            report,
            None,
            False,
            f"Report created, but citation validation failed ({type(exc).__name__}).",
        )


st.set_page_config(page_title="FinAgent Fraud Review", layout="wide")
st.title("FinAgent Fraud Review")
st.caption("Detector flags are screening signals. A human analyst makes the final decision.")

cases, load_warning = _load_cases()
if load_warning:
    st.warning(load_warning)

if not cases:
    st.sidebar.header("Flagged transactions")
    st.info("No transactions exceed the configured detector threshold.")
    st.stop()

st.sidebar.header("Flagged transactions")
st.sidebar.caption("Select a case to review its score and explanation.")
choice = st.sidebar.radio(
    "Select a transaction",
    options=cases,
    format_func=lambda case: f"#{case.txn_id} · score {case.score:.1%}",
    label_visibility="collapsed",
)

st.header(f"Transaction {choice.txn_id}")
st.caption("Review the detector evidence, then gather supporting information for an analyst.")
score_col, flag_col = st.columns([1, 2])
score_col.metric("Detector score", f"{choice.score:.1%}")
flag_col.info("This score is a screening signal. It is not a fraud determination.")

left, right = st.columns([1, 1])
with left:
    st.subheader("Transaction details")
    st.json(choice.txn)

with right:
    st.subheader("SHAP explanation")
    if choice.top_shap:
        chart_data = [
            {"Feature": item.feature, "SHAP impact": item.shap}
            for item in choice.top_shap
        ]
        st.bar_chart(chart_data, x="Feature", y="SHAP impact", horizontal=True)
        st.dataframe(
            [
                {"Feature": item.feature, "Value": item.value, "SHAP impact": item.shap}
                for item in choice.top_shap
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No SHAP values are available for this case.")

if st.button("Investigate", type="primary"):
    with st.spinner("Gathering evidence and preparing the report…"):
        report, validation, is_mock, warning = _investigate(choice)
    st.session_state.setdefault("investigation_reports", {})[choice.txn_id] = {
        "report": report,
        "validation": validation,
        "is_mock": is_mock,
        "warning": warning,
    }

saved = st.session_state.get("investigation_reports", {}).get(choice.txn_id)
if saved:
    st.divider()
    st.subheader("Investigation report")
    if saved["warning"]:
        st.warning(saved["warning"])
    st.markdown(to_markdown(saved["report"]))
    if saved["is_mock"]:
        st.caption("This mock report is for interface development and is not an investigation result.")
    elif saved["validation"] is not None:
        validation = saved["validation"]
        st.subheader("Citation validation")
        st.write(
            {
                "passed": validation.passed,
                "citation_accuracy": validation.citation_accuracy,
                "issues": validation.issues,
            }
        )
