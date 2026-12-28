"""SHARED CONTRACTS between modules. FROZEN after Day 1.
Any change needs a PR approved by all 4 members. See docs/INTERFACES.md.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ShapFeature(BaseModel):
    feature: str
    value: float
    shap: float  # positive = pushes toward fraud


class DetectorOutput(BaseModel):
    txn_id: int
    score: float = Field(ge=0, le=1)
    flagged: bool
    top_shap: list[ShapFeature]
    txn: dict  # raw transaction fields (type, amount, step, nameOrig, nameDest, ...)


class RetrievedChunk(BaseModel):
    source: str            # e.g. "SBP AML/CFT/CPF Regulations 2021"
    page: Optional[int] = None
    text: str
    score: float


class RuleHit(BaseModel):
    rule_id: str
    name: str
    description: str
    source_ref: str        # which document/section supports the rule


class Finding(BaseModel):
    claim: str
    evidence_type: Literal["shap", "history", "graph", "rule", "document"]
    evidence_ref: str      # e.g. "shap:amount", "rule:R2", "doc:SBP-2021 p.12"


class InvestigationReport(BaseModel):
    txn_id: int
    summary: str
    findings: list[Finding]
    recommended_action: Literal["escalate_to_analyst", "monitor", "no_action"]
    # NOTE: the agent never decides fraud. The analyst does.


class ValidationResult(BaseModel):
    passed: bool
    issues: list[str] = []
    citation_accuracy: float = 0.0
