from __future__ import annotations

import json

from finagent.rag import verify


def test_verify_quote_normalizes_whitespace_and_matches_source_and_page(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    chunks = [{
        "doc_name": "SBP AML Regulations 2021",
        "doc_date": "2021",
        "section_heading": "Regulation 5",
        "page": 12,
        "text": "Reporting entities must verify customer identity before onboarding.",
    }]
    (store / "chunks.jsonl").write_text(
        "".join(json.dumps(chunk) + "\n" for chunk in chunks), encoding="utf-8"
    )
    monkeypatch.setattr(verify, "load_config", lambda: {"paths": {"vector_store": "store"}})
    monkeypatch.setattr(verify, "path", lambda _: store)

    assert verify.verify_quote(
        "SBP AML Regulations 2021 | 2021 | Regulation 5", 12,
        "must   VERIFY customer\nidentity before",
    )
    assert not verify.verify_quote("SBP AML Regulations 2021", 13, "verify customer identity")
    assert not verify.verify_quote("Different document", 12, "verify customer identity")
    assert not verify.verify_quote("SBP AML Regulations 2021", 12, "onboarding verify")


def test_verify_quote_returns_false_for_missing_index(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "load_config", lambda: {"paths": {"vector_store": "store"}})
    monkeypatch.setattr(verify, "path", lambda _: tmp_path / "missing")

    assert not verify.verify_quote("doc", 1, "quoted words")
