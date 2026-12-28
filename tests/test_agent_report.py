from finagent.agent import agent
from finagent.agent.report import to_markdown
from finagent.mocks import mock_case
from finagent.validator.validate import validate_report


def test_offline_investigation_builds_valid_cited_report(monkeypatch):
    case = mock_case()
    graph_result = {
        "tool": "get_graph_context",
        "account_id": "C_MOCK_2",
        "context": {"incoming_count": 3, "outgoing_count": 1},
    }
    evidence_result = {
        "tool": "get_document_and_rule_evidence",
        "documents": [{
            "source": "SBP AML Rules | 2021 | section unavailable",
            "page": 12,
            "text": "Example evidence passage.",
            "score": 0.8,
        }],
        "rules": [{
            "rule_id": "R1",
            "name": "Configured indicator",
            "description": "A test indicator matched.",
            "source_ref": "Test source",
        }],
    }
    monkeypatch.setattr(agent, "dispatch_tool", lambda name, *args, **kwargs: (
        graph_result if name == "get_graph_context" else evidence_result
    ))
    monkeypatch.setattr(agent, "_write_cached_report", lambda *args, **kwargs: None)

    report = agent._offline_investigation(case)

    assert agent.get_report_generation_mode(report) == "offline"
    result = validate_report(report, case)
    assert result.passed
    assert result.citation_accuracy == 1.0
    rendered = to_markdown(report)
    assert "For analyst review" in rendered
    assert "does not determine whether fraud occurred" in rendered


def test_no_rag_mode_uses_only_shap_and_graph_evidence(monkeypatch):
    case = mock_case()
    graph_result = {
        "tool": "get_graph_context",
        "account_id": "C_MOCK_2",
        "context": {"incoming_count": 3, "outgoing_count": 1},
    }

    def dispatch(name, *args, **kwargs):
        assert name == "get_graph_context"
        return graph_result

    monkeypatch.setattr(agent, "_read_cached_report", lambda selected, **kwargs: None)
    monkeypatch.setattr(agent, "_write_cached_report", lambda *args, **kwargs: None)
    monkeypatch.setattr(agent, "_has_provider_key", lambda: False)
    monkeypatch.setattr(agent, "dispatch_tool", dispatch)

    report = agent._investigate_without_rag(case)

    assert {finding.evidence_type for finding in report.findings} == {"shap", "graph"}
    assert validate_report(report, case).passed
    assert agent._report_cache_path(case) != agent._report_cache_path(case, include_rag=False)


def test_temporary_llm_unavailable_uses_cited_offline_report(monkeypatch):
    case = mock_case()

    class GoogleAPIError(Exception):
        status_code = 503

    class UnavailableModel:
        def invoke(self, messages):
            raise GoogleAPIError("503 UNAVAILABLE: high demand")

    class UnavailableLLM:
        def bind_tools(self, schemas):
            return UnavailableModel()

    graph_result = {
        "tool": "get_graph_context",
        "account_id": "C_MOCK_2",
        "context": {"incoming_count": 2, "outgoing_count": 1},
    }
    evidence_result = {
        "tool": "get_document_and_rule_evidence",
        "documents": [{
            "source": "SBP AML Rules | 2021 | section unavailable",
            "page": 12,
            "text": "Example evidence passage.",
            "score": 0.8,
        }],
        "rules": [],
    }
    monkeypatch.setattr(agent, "_read_cached_report", lambda selected, **kwargs: None)
    monkeypatch.setattr(agent, "load_llm_settings", lambda: agent.LLMSettings(
        provider="gemini", model="test", temperature=0.1, max_steps=2,
    ))
    monkeypatch.setattr(agent, "_has_provider_key", lambda: True)
    monkeypatch.setattr(agent, "create_chat_model", lambda settings: UnavailableLLM())
    monkeypatch.setattr(agent, "dispatch_tool", lambda name, *args, **kwargs: (
        graph_result if name == "get_graph_context" else evidence_result
    ))
    monkeypatch.setattr(agent, "_write_cached_report", lambda *args, **kwargs: None)

    report = agent.investigate(case)

    assert agent.get_report_generation_mode(report) == "offline-fallback:gemini"
    assert "Example evidence passage" in report.summary
    assert validate_report(report, case).passed
