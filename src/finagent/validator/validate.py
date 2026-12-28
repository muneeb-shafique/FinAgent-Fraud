"""Validate report citations against evidence collected by the agent."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from ..agent.agent import get_report_tool_evidence
from ..schemas import DetectorOutput, InvestigationReport, ValidationResult

_DOCUMENT_REF = re.compile(r"^doc:(.+) p\.(\d+)$")
_QUOTED_TEXT = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
_SUMMARY_REF = re.compile(r"\[([^\[\]]+)\]")


def validate_report(report: InvestigationReport, case: DetectorOutput) -> ValidationResult:
    """Check each finding's citation and verify explicit document quotes when possible."""
    issues: list[str] = []
    if report.txn_id != case.txn_id:
        issues.append("Report transaction ID does not match the supplied case.")
    if not case.flagged:
        issues.append("Validation requires a case already flagged by the detector.")
    if not report.findings:
        issues.append("Report has no cited findings to validate.")

    tool_results = get_report_tool_evidence(report)
    available_refs = {f"shap:{feature.feature}" for feature in case.top_shap}
    documents: list[dict[str, Any]] = []
    for result in tool_results:
        tool = result.get("tool")
        if tool == "get_account_history":
            available_refs.add(f"history:{result.get('account_id', '')}")
        elif tool == "get_graph_context":
            available_refs.add(f"graph:{result.get('account_id', '')}")
        elif tool == "get_document_and_rule_evidence":
            documents.extend(item for item in result.get("documents", []) if isinstance(item, dict))
            for document in result.get("documents", []):
                if document.get("source"):
                    page = document.get("page")
                    ref = f"doc:{document['source']} p.{page}" if page is not None else f"doc:{document['source']}"
                    available_refs.add(ref)
            for rule in result.get("rules", []):
                if rule.get("rule_id"):
                    available_refs.add(f"rule:{rule['rule_id']}")

    supported = 0
    summary_sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", report.summary.strip())
        if sentence.strip()
    ]
    for index, sentence in enumerate(summary_sentences, start=1):
        refs = _SUMMARY_REF.findall(sentence)
        if not refs:
            issues.append(f"Summary sentence {index} has no evidence reference.")
            continue
        if any(ref not in available_refs for ref in refs):
            unknown = sorted(ref for ref in refs if ref not in available_refs)
            issues.append(f"Summary sentence {index} cites evidence not collected: {unknown}")
            continue
        supported += 1

    for index, finding in enumerate(report.findings, start=1):
        ref = finding.evidence_ref.strip()
        if not ref:
            issues.append(f"Finding {index} has no evidence reference.")
            continue
        expected_prefix = {
            "shap": "shap:", "history": "history:", "graph": "graph:",
            "rule": "rule:", "document": "doc:",
        }[finding.evidence_type]
        if not ref.startswith(expected_prefix):
            issues.append(f"Finding {index} citation type does not match its evidence type.")
            continue
        if ref not in available_refs:
            issues.append(f"Finding {index} cites evidence not collected for this report: {ref}")
            continue

        if finding.evidence_type == "document":
            match = _DOCUMENT_REF.fullmatch(ref)
            if not match:
                issues.append(f"Finding {index} document citation must include its physical page.")
                continue
            source, page_text = match.groups()
            page = int(page_text)
            matching_docs = [
                doc for doc in documents
                if str(doc.get("source", "")) == source and doc.get("page") == page
            ]
            if not matching_docs:
                issues.append(f"Finding {index} document source and page were not returned by retrieval.")
                continue
            quotes = [left or right for left, right in _QUOTED_TEXT.findall(finding.claim)]
            if quotes and not all(_verify_document_quote(source, page, quote, matching_docs) for quote in quotes):
                issues.append(f"Finding {index} contains a document quote that could not be verified.")
                continue
        supported += 1

    claim_count = len(report.findings) + len(summary_sentences)
    accuracy = supported / claim_count if claim_count else 0.0
    return ValidationResult(passed=not issues, issues=issues, citation_accuracy=accuracy)


def _verify_document_quote(source: str, page: int, quote: str, docs: list[dict[str, Any]]) -> bool:
    """Check a quoted phrase against the index and the retrieved passage text."""
    normalized_quote = _normalize(quote)
    if not normalized_quote:
        return False
    passage_match = any(normalized_quote in _normalize(str(doc.get("text", ""))) for doc in docs)
    if not passage_match:
        return False
    try:
        from ..rag.verify import verify_quote
    except ImportError:
        return passage_match
    return bool(verify_quote(source, page, quote))


def _normalize(text: str) -> str:
    """Normalize Unicode and whitespace for quote matching."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
