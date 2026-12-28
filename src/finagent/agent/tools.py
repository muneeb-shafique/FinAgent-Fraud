"""LLM tool schemas and dispatch for investigation evidence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..schemas import DetectorOutput
from ..detector.graph import get_account_history, get_graph_context
from ..rag.retriever import retrieve
from ..rules.engine import evaluate_rules


# OpenAI-compatible function tool schemas; Groq and LangChain can both consume these.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_account_history",
            "description": "Get recent transactions for an account as historical evidence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Account identifier from the case."},
                    "limit": {"type": "integer", "description": "Maximum history events (1 to 100).", "default": 20},
                },
                "required": ["account_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_graph_context",
            "description": "Get graph-derived context for an account as investigation evidence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "Account identifier from the case."},
                },
                "required": ["account_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_document_and_rule_evidence",
            "description": "Retrieve relevant AML document passages and evaluate configured rules for the flagged case.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Question to search in the AML documents."},
                    "top_k": {"type": "integer", "description": "Maximum document passages to return (1 to 10).", "default": 4},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]

_TOOL_NAMES = {tool["function"]["name"] for tool in TOOL_SCHEMAS}


def _plain(value: Any) -> Any:
    """Convert Pydantic models and nested results into JSON-friendly values."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict") and callable(value.dict):
        return value.dict()
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _required_string(arguments: Mapping[str, Any], name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Tool argument '{name}' must be a non-empty string")
    return value.strip()


def _bounded_int(arguments: Mapping[str, Any], name: str, default: int, maximum: int) -> int:
    value = arguments.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"Tool argument '{name}' must be an integer from 1 to {maximum}")
    return value


def _case_values(case: DetectorOutput | Mapping[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    """Return the case flag and raw transaction without changing shared schemas."""
    if case is None:
        raise ValueError("A case is required for document and rule evidence")
    if isinstance(case, Mapping):
        flagged = bool(case.get("flagged", False))
        txn = case.get("txn", {})
    else:
        flagged = bool(case.flagged)
        txn = case.txn
    if not isinstance(txn, Mapping):
        raise ValueError("Case transaction must be a mapping")
    if not flagged:
        raise ValueError("Evidence tools are only available for flagged cases")
    return flagged, dict(txn)


def dispatch_tool(
    tool_name: str,
    arguments: Mapping[str, Any],
    *,
    case: DetectorOutput | Mapping[str, Any] | None = None,
    graph_ctx: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a named tool and return JSON-friendly evidence with source metadata."""
    if tool_name not in _TOOL_NAMES:
        raise ValueError(f"Unknown investigation tool: {tool_name}")
    if not isinstance(arguments, Mapping):
        raise ValueError("Tool arguments must be an object")

    if tool_name == "get_account_history":
        account_id = _required_string(arguments, "account_id")
        limit = _bounded_int(arguments, "limit", default=20, maximum=100)
        as_of_step = None
        if case is not None:
            _, txn = _case_values(case)
            as_of_step = txn.get("step")
        events = (get_account_history(account_id, limit) if as_of_step is None
                  else get_account_history(account_id, limit, as_of_step))
        return {"tool": tool_name, "account_id": account_id, "events": _plain(events[:limit])}

    if tool_name == "get_graph_context":
        account_id = _required_string(arguments, "account_id")
        as_of_step = None
        if case is not None:
            _, txn = _case_values(case)
            as_of_step = txn.get("step")
        context = (get_graph_context(account_id) if as_of_step is None
                   else get_graph_context(account_id, as_of_step))
        return {"tool": tool_name, "account_id": account_id, "context": _plain(context)}

    query = _required_string(arguments, "query")
    top_k = _bounded_int(arguments, "top_k", default=4, maximum=10)
    _, txn = _case_values(case)
    destination = str(txn.get("nameDest", "")).strip()
    if graph_ctx is None:
        graph_ctx = get_graph_context(destination, txn.get("step")) if destination else {}

    documents = retrieve(query, top_k)
    rules = evaluate_rules(txn, dict(graph_ctx))
    return {
        "tool": tool_name,
        "query": query,
        "documents": [
            {
                "source": str(_plain(chunk).get("source", "Unknown document")),
                "page": _plain(chunk).get("page"),
                "text": str(_plain(chunk).get("text", "")),
                "score": _plain(chunk).get("score"),
            }
            for chunk in documents
        ],
        "rules": [
            {
                "rule_id": str(_plain(rule).get("rule_id", "")),
                "name": str(_plain(rule).get("name", "")),
                "description": str(_plain(rule).get("description", "")),
                "source_ref": str(_plain(rule).get("source_ref", "")),
            }
            for rule in rules
        ],
    }
