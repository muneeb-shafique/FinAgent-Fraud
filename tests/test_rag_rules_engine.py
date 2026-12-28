from __future__ import annotations

import logging

import pytest
import yaml

from finagent.rules import engine


def _set_rules(tmp_path, monkeypatch, scale_factor="1.0"):
    rules_path = tmp_path / "rules.yaml"
    rules_path.write_text(yaml.safe_dump({
        "ctr_threshold_pkr": 1000,
        "rules": [
            {"id": "R1", "name": "Near CTR", "source_ref": "TODO: verify R1"},
            {"id": "R2", "name": "Many senders", "unique_senders_threshold": 10,
             "source_ref": "TODO: verify R2"},
            {"id": "R3", "name": "Rapid movement", "lookback_steps": 24,
             "similar_amount_tolerance": 0.1, "source_ref": "TODO: verify R3"},
            {"id": "R4", "name": "Large cash-out", "lookback_steps": 24,
             "source_ref": "TODO: verify R4"},
            {"id": "R5", "name": "High graph degree", "degree_threshold": 10,
             "source_ref": "TODO: verify R5"},
            {"id": "R6", "name": "CTR threshold", "source_ref": "FMU verified citation"},
            {"id": "R7", "name": "Batch party information incomplete",
             "source_ref": "SBP 2021, PDF p. 28"},
        ],
    }), encoding="utf-8")
    monkeypatch.setattr(engine, "load_config", lambda: {"paths": {"rules": "rules"}})
    monkeypatch.setattr(engine, "path", lambda _: rules_path)
    monkeypatch.setattr(
        engine,
        "env",
        lambda name, default=None: scale_factor if name == "PKR_SCALE_FACTOR" else default,
    )


def test_r1_to_r3_match_and_keep_yaml_sources(tmp_path, monkeypatch, caplog):
    _set_rules(tmp_path, monkeypatch)
    transaction = {"type": "CASH_OUT", "amount": 950, "step": 120}
    graph = {
        "unique_senders_to_dest": 12,
        "degree": 15,
        "recent_transactions": [{"type": "TRANSFER", "amount": 1000, "step": 100}],
    }

    with caplog.at_level(logging.WARNING):
        hits = engine.evaluate_rules(transaction, graph)

    assert [hit.rule_id for hit in hits] == ["R1", "R2", "R3", "R5"]
    assert all(hit.source_ref.startswith("TODO") for hit in hits)
    assert "unresolved source reference" in caplog.text


def test_r4_requires_cashout_above_yaml_ctr_and_prior_transfer(tmp_path, monkeypatch):
    _set_rules(tmp_path, monkeypatch)
    transaction = {"type": "CASH_OUT", "amount": 1200, "step": 120}

    hits = engine.evaluate_rules(transaction, {
        "recent_transactions": [{"type": "TRANSFER", "amount": 1500, "step": 110}],
    })

    assert [hit.rule_id for hit in hits] == ["R4", "R6"]


def test_missing_graph_keys_history_or_threshold_skip_rules(tmp_path, monkeypatch):
    _set_rules(tmp_path, monkeypatch)
    assert engine.evaluate_rules({"type": "TRANSFER", "amount": 1200, "step": 120}, {}) == []

    rules_path = tmp_path / "rules.yaml"
    data = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    data["ctr_threshold_pkr"] = None
    rules_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert engine.evaluate_rules({"amount": 950}, {}) == []


def test_r3_skips_non_cashout_and_out_of_window_history(tmp_path, monkeypatch):
    _set_rules(tmp_path, monkeypatch)
    near_amount = {"type": "CASH_OUT", "amount": 1000, "step": 200}
    too_old = {"recent_transactions": [{"type": "TRANSFER", "amount": 1000, "step": 170}]}
    hits = engine.evaluate_rules(near_amount, too_old)
    assert [hit.rule_id for hit in hits] == ["R6"]

    transfer_txn = {"type": "TRANSFER", "amount": 1000, "step": 120}
    recent = {"recent_transactions": [{"type": "TRANSFER", "amount": 1000, "step": 110}]}
    assert engine.evaluate_rules(transfer_txn, recent) == []


def test_r5_uses_configured_graph_degree_and_skips_missing_key(tmp_path, monkeypatch):
    _set_rules(tmp_path, monkeypatch)

    hits = engine.evaluate_rules({}, {"degree": 10})
    assert [hit.rule_id for hit in hits] == ["R5"]
    assert engine.evaluate_rules({}, {}) == []


def test_r6_marks_cash_deposit_or_withdrawal_at_ctr_threshold(tmp_path, monkeypatch):
    _set_rules(tmp_path, monkeypatch)

    hits = engine.evaluate_rules({"type": "CASH_IN", "amount": 1000}, {})
    assert [hit.rule_id for hit in hits] == ["R6"]
    assert engine.evaluate_rules({"type": "TRANSFER", "amount": 1000}, {}) == []


def test_pkr_scale_factor_converts_amounts_before_ctr_comparisons(tmp_path, monkeypatch):
    _set_rules(tmp_path, monkeypatch, scale_factor="2")

    near_threshold = engine.evaluate_rules(
        {"type": "CASH_OUT", "amount": 475},
        {},
    )
    above_threshold = engine.evaluate_rules(
        {"type": "CASH_OUT", "amount": 600, "step": 120},
        {"recent_transactions": [{"type": "TRANSFER", "amount": 1500, "step": 110}]},
    )

    assert [hit.rule_id for hit in near_threshold] == ["R1"]
    assert [hit.rule_id for hit in above_threshold] == ["R4", "R6"]


def test_pkr_scale_factor_must_be_finite_and_positive(tmp_path, monkeypatch):
    _set_rules(tmp_path, monkeypatch, scale_factor="0")

    with pytest.raises(ValueError, match="PKR_SCALE_FACTOR"):
        engine.evaluate_rules({"type": "CASH_IN", "amount": 1000}, {})


def test_r7_checks_party_information_for_single_originator_batch(tmp_path, monkeypatch):
    _set_rules(tmp_path, monkeypatch)
    batch_ctx = {
        "cross_border_batch_from_single_originator": True,
        "originator_info_complete": True,
        "beneficiary_info_complete": False,
    }

    hits = engine.evaluate_rules({}, batch_ctx)
    assert [hit.rule_id for hit in hits] == ["R7"]
    assert hits[0].source_ref == "SBP 2021, PDF p. 28"
    assert engine.evaluate_rules({}, {
        **batch_ctx,
        "beneficiary_info_complete": True,
    }) == []
    assert engine.evaluate_rules({}, {"cross_border_batch_from_single_originator": True}) == []
