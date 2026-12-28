from finagent.agent import agent
from finagent.mocks import mock_case
from finagent.validator.validate import validate_report


def test_offline_agent_and_validator_contract_without_model_or_llm(monkeypatch):
    case = mock_case()
    monkeypatch.setattr(agent, "_has_provider_key", lambda: False)
    monkeypatch.setattr(agent, "_read_cached_report", lambda case, **kwargs: None)
    monkeypatch.setattr(agent, "_write_cached_report", lambda *args, **kwargs: None)

    def dispatch(name, arguments, **kwargs):
        if name == "get_graph_context":
            return {
                "tool": name,
                "account_id": arguments["account_id"],
                "context": {"incoming_count": 2, "outgoing_count": 1},
            }
        return {"tool": name, "documents": [], "rules": []}

    monkeypatch.setattr(agent, "dispatch_tool", dispatch)

    report = agent.investigate(case)

    assert report.txn_id == case.txn_id
    assert validate_report(report, case).passed
