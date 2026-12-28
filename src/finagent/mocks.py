"""Fake data so every member can work in parallel from Day 1.
Replace calls with real modules when ready. OWNER: Dayyan.
"""
from .schemas import (
    DetectorOutput,
    Finding,
    InvestigationReport,
    RetrievedChunk,
    RuleHit,
    ShapFeature,
)


def mock_case(txn_id: int = 1) -> DetectorOutput:
    return DetectorOutput(
        txn_id=txn_id, score=0.93, flagged=True,
        top_shap=[ShapFeature(feature="amount", value=1_950_000.0, shap=1.8),
                  ShapFeature(feature="type_TRANSFER", value=1.0, shap=0.9)],
        txn={"type": "TRANSFER", "amount": 1_950_000.0, "step": 120,
             "nameOrig": "C_MOCK_1", "nameDest": "C_MOCK_2"},
    )


def mock_report(case: DetectorOutput) -> InvestigationReport:
    """Return a clearly labeled, SHAP-cited report for UI development."""
    feature = case.top_shap[0] if case.top_shap else None
    findings = []
    if feature:
        findings.append(Finding(
            claim=(
                f"Mock finding: {feature.feature} has SHAP impact "
                f"{feature.shap:.4f}; review this feature with other evidence."
            ),
            evidence_type="shap",
            evidence_ref=f"shap:{feature.feature}",
        ))
        summary = (
            f"Mock explanation: {feature.feature} influenced the screening signal "
            f"[shap:{feature.feature}]. This clue does not establish wrongdoing "
            f"[shap:{feature.feature}]."
        )
    else:
        summary = "No model explanation was available for this case."
    return InvestigationReport(
        txn_id=case.txn_id,
        summary=summary,
        findings=findings,
        recommended_action="escalate_to_analyst",
    )


def mock_chunks() -> list[RetrievedChunk]:
    return [RetrievedChunk(source="MOCK SBP Regulations", page=1,
                           text="Mock text about suspicious transactions.", score=0.8)]


def mock_rule_hits() -> list[RuleHit]:
    return [RuleHit(rule_id="R1", name="Amount just below CTR threshold",
                    description="Mock rule hit", source_ref="MOCK")]


def mock_history(account_id: str) -> list[dict]:
    return [{"step": 100, "type": "CASH_IN", "amount": 5000.0}]


def mock_graph(account_id: str) -> dict:
    return {"account": account_id, "unique_senders_to_dest": 14, "degree": 15}
