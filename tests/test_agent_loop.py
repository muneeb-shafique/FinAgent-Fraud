from __future__ import annotations

from types import SimpleNamespace

import pytest

from finagent.agent import agent
from finagent.mocks import mock_case
from finagent.schemas import Finding, InvestigationReport


class FakeToolModel:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return SimpleNamespace(tool_calls=[{
                "id": "call-1",
                "name": "get_graph_context",
                "args": {"account_id": "C_MOCK_2"},
            }])
        return SimpleNamespace(tool_calls=[])


class RepeatingToolModel:
    """Fake model that keeps requesting a tool until the agent's limit."""

    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return SimpleNamespace(tool_calls=[{
            "id": f"call-{self.calls}",
            "name": "get_graph_context",
            "args": {"account_id": "C_MOCK_2"},
        }])


class FakeLLM:
    def __init__(self):
        self.tool_model = FakeToolModel()
        self.final_calls = 0

    def bind_tools(self, schemas):
        assert len(schemas) == 3
        return self.tool_model

    def with_structured_output(self, schema):
        assert schema is InvestigationReport
        return self

    def invoke(self, messages):
        self.final_calls += 1
        return InvestigationReport(
            txn_id=999,
            summary="The case needs analyst review.",
            findings=[
                Finding(claim="Amount SHAP evidence was provided.",
                        evidence_type="shap", evidence_ref="shap:amount"),
                Finding(claim="Unsupported claim.",
                        evidence_type="graph", evidence_ref="graph:made-up"),
            ],
            recommended_action="escalate_to_analyst",
        )


def test_investigate_runs_bounded_tool_loop_and_filters_unknown_citations(monkeypatch):
    fake_llm = FakeLLM()
    dispatched = []
    monkeypatch.setattr(agent, "_read_cached_report", lambda case, **kwargs: None)
    monkeypatch.setattr(agent, "_write_cached_report", lambda case, report, evidence, **kwargs: None)
    monkeypatch.setattr(agent, "load_llm_settings", lambda: agent.LLMSettings(
        provider="groq", model="test", temperature=0.1, max_steps=2,
    ))
    monkeypatch.setattr(agent, "_has_provider_key", lambda: True)
    monkeypatch.setattr(agent, "create_chat_model", lambda settings: fake_llm)
    monkeypatch.setattr(agent, "dispatch_tool", lambda name, args, **kwargs: (
        dispatched.append((name, args)) or {"tool": name, "account_id": args["account_id"], "context": {}}
    ))

    report = agent.investigate(mock_case())

    assert fake_llm.tool_model.calls == 1
    assert fake_llm.final_calls == 1
    assert len(dispatched) == 1
    assert report.txn_id == mock_case().txn_id
    assert [finding.evidence_ref for finding in report.findings] == ["shap:amount"]
    assert agent.get_report_generation_mode(report) == "llm:groq"


def test_investigate_rejects_unflagged_case_before_initializing_model(monkeypatch):
    case = mock_case()
    case.flagged = False
    monkeypatch.setattr(agent, "create_chat_model", lambda settings: pytest.fail("LLM must not initialize"))

    with pytest.raises(ValueError, match="already flagged"):
        agent.investigate(case)


def test_investigate_stops_at_eight_steps_and_returns_report_schema(monkeypatch):
    fake_llm = FakeLLM()
    fake_llm.tool_model = RepeatingToolModel()
    dispatched = []
    case = mock_case()
    monkeypatch.setattr(agent, "_read_cached_report", lambda case, **kwargs: None)
    monkeypatch.setattr(agent, "_write_cached_report", lambda case, report, evidence, **kwargs: None)
    monkeypatch.setattr(agent, "load_llm_settings", lambda: agent.LLMSettings(
        provider="gemini", model="test-model", temperature=0.1, max_steps=8,
    ))
    monkeypatch.setattr(agent, "_has_provider_key", lambda: True)
    monkeypatch.setattr(agent, "create_chat_model", lambda settings: fake_llm)
    monkeypatch.setattr(agent, "dispatch_tool", lambda name, args, **kwargs: (
        dispatched.append((name, args))
        or {"tool": name, "account_id": args["account_id"], "context": {"degree": 2}}
    ))

    report = agent.investigate(case)

    assert isinstance(report, InvestigationReport)
    assert report.txn_id == case.txn_id
    assert report.recommended_action == "escalate_to_analyst"
    assert fake_llm.tool_model.calls == 7
    assert fake_llm.final_calls == 1
    assert len(dispatched) == 7
