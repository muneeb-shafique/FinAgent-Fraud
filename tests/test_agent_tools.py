from __future__ import annotations

import pytest

from finagent.agent import tools
from finagent.mocks import (
    mock_case,
    mock_chunks,
    mock_graph,
    mock_history,
    mock_rule_hits,
)


def test_tool_schemas_expose_three_named_functions():
    names = [schema["function"]["name"] for schema in tools.TOOL_SCHEMAS]

    assert names == [
        "get_account_history",
        "get_graph_context",
        "get_document_and_rule_evidence",
    ]
    assert all(schema["function"]["parameters"]["type"] == "object"
               for schema in tools.TOOL_SCHEMAS)


def test_dispatch_history_graph_and_document_rule_tools(monkeypatch):
    monkeypatch.setattr(
        tools, "get_account_history",
        lambda account_id, limit: mock_history(account_id)[:limit],
    )
    monkeypatch.setattr(tools, "get_graph_context", mock_graph)
    monkeypatch.setattr(tools, "retrieve", lambda query, top_k: mock_chunks()[:top_k])
    monkeypatch.setattr(tools, "evaluate_rules", lambda txn, graph_ctx: mock_rule_hits())

    history = tools.dispatch_tool(
        "get_account_history", {"account_id": "C1", "limit": 2}
    )
    assert len(history["events"]) == 1
    assert history["account_id"] == "C1"

    graph = tools.dispatch_tool("get_graph_context", {"account_id": "C2"})
    assert graph["context"]["degree"] == 15

    case = mock_case()
    combined = tools.dispatch_tool(
        "get_document_and_rule_evidence",
        {"query": "reporting threshold", "top_k": 2},
        case=case,
        graph_ctx={"unique_senders_to_dest": 3},
    )

    assert combined["query"] == "reporting threshold"
    assert combined["documents"][0]["source"] == "MOCK SBP Regulations"
    assert combined["documents"][0]["page"] == 1
    assert combined["rules"][0]["source_ref"] == "MOCK"


def test_document_rule_tool_requires_flagged_case():
    case = mock_case()
    case.flagged = False

    with pytest.raises(ValueError, match="only available for flagged cases"):
        tools.dispatch_tool(
            "get_document_and_rule_evidence", {"query": "AML"}, case=case
        )


def test_dispatcher_rejects_unknown_tools_and_invalid_limits():
    with pytest.raises(ValueError, match="Unknown investigation tool"):
        tools.dispatch_tool("unknown", {})

    with pytest.raises(ValueError, match="from 1 to 100"):
        tools.dispatch_tool("get_account_history", {"account_id": "C1", "limit": 101})
