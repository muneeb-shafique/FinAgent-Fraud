from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import dotenv

from finagent.agent import agent


def test_load_llm_settings_reads_env_values(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.25")
    monkeypatch.setenv("LLM_MAX_STEPS", "6")

    settings = agent.load_llm_settings()

    assert settings == agent.LLMSettings("groq", "test-model", 0.25, 6)


@pytest.mark.parametrize("value", ["0", "9", "many"])
def test_load_llm_settings_rejects_invalid_step_limit(monkeypatch, value):
    monkeypatch.setenv("LLM_MAX_STEPS", value)

    with pytest.raises(ValueError, match="LLM_MAX_STEPS"):
        agent.load_llm_settings()


def test_create_chat_model_uses_groq_settings_without_calling_api(monkeypatch):
    seen = {}

    class FakeChatGroq:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setitem(sys.modules, "langchain_groq", SimpleNamespace(ChatGroq=FakeChatGroq))
    monkeypatch.setenv("GROQ_API_KEY", "test-secret")
    settings = agent.LLMSettings("groq", "test-model", 0.3, 8)

    model = agent.create_chat_model(settings)

    assert isinstance(model, FakeChatGroq)
    assert seen == {"model": "test-model", "temperature": 0.3, "api_key": "test-secret"}


def test_create_chat_model_requires_local_api_key(monkeypatch):
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        agent.create_chat_model(agent.LLMSettings("groq", "test-model", 0.1, 8))


def test_create_chat_model_uses_gemini_settings_without_calling_api(monkeypatch):
    seen = {}

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "langchain_google_genai",
        SimpleNamespace(ChatGoogleGenerativeAI=FakeChatGoogleGenerativeAI),
    )
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-secret")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    settings = agent.LLMSettings("gemini", "gemini-4-hydrogen", 0.2, 8)

    model = agent.create_chat_model(settings)

    assert isinstance(model, FakeChatGoogleGenerativeAI)
    assert seen == {
        "model": "gemini-4-hydrogen",
        "temperature": 0.2,
        "google_api_key": "test-gemini-secret",
        "request_timeout": 60,
        "retries": 0,
    }


def test_create_chat_model_accepts_google_api_key_fallback(monkeypatch):
    seen = {}

    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "langchain_google_genai",
        SimpleNamespace(ChatGoogleGenerativeAI=FakeChatGoogleGenerativeAI),
    )
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-test-secret")

    agent.create_chat_model(agent.LLMSettings("google", "gemini-4-hydrogen", 0.1, 8))

    assert seen["google_api_key"] == "google-test-secret"
