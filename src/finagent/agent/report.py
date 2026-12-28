"""Render an analyst-facing investigation draft as Markdown."""
from ..schemas import InvestigationReport


def to_markdown(report: InvestigationReport) -> str:
    """Render a concise report with evidence references and review disclaimer."""
    lines = [f"# Investigation draft — transaction {report.txn_id}", "", report.summary, "", "## Findings"]
    lines.extend(f"- {item.claim} [{item.evidence_ref}]" for item in report.findings)
    lines.extend(["", f"**Recommended action:** {report.recommended_action}", "", "For analyst review. This draft does not determine whether fraud occurred."])
    return "\n".join(lines)
