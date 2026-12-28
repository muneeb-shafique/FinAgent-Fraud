import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from finagent.detector.evaluate import evaluate, select_threshold_min_precision
from finagent.detector.features import DROP, build_features
from finagent.detector.data import time_split, time_split_train_validation_test
from finagent.detector.mlp import run_mlp_comparison
from finagent.detector import predict


class FixedProbabilityModel:
    def predict_proba(self, features):
        return np.array([[0.9, 0.1], [0.4, 0.6], [0.1, 0.9], [0.2, 0.8]])


def test_build_features_excludes_leakage_and_target_columns():
    frame = pd.DataFrame({
        "step": [1, 2],
        "type": ["PAYMENT", "TRANSFER"],
        "amount": [10.0, 20.0],
        "oldbalanceOrg": [100.0, 200.0],
        "newbalanceOrig": [90.0, 180.0],
        "isFlaggedFraud": [0, 0],
        "nameOrig": ["A", "B"],
        "nameDest": ["C", "D"],
        "isFraud": [0, 1],
    })

    features = build_features(frame)

    assert not (set(features.columns) & DROP)
    assert {"step", "amount", "log_amount", "type_PAYMENT", "type_TRANSFER"} <= set(features.columns)


def test_score_transaction_uses_detector_features_and_configured_threshold(monkeypatch):
    class FixedModel:
        def predict_proba(self, features):
            self.features = features
            return np.array([[0.15, 0.85]])

    model = FixedModel()
    monkeypatch.setattr(predict, "_bundle", lambda: (
        model, ["amount", "log_amount", "step", "type_TRANSFER"], 0.5,
    ))
    monkeypatch.setattr(predict, "env", lambda name: "0.8" if name == "FLAG_THRESHOLD" else None)
    monkeypatch.setattr(predict, "top_shap", lambda selected, features: [])

    case = predict.score_transaction({
        "step": 25,
        "type": "TRANSFER",
        "amount": 1000.0,
        "nameOrig": "sender",
        "nameDest": "receiver",
    }, txn_id=-1)

    assert case.score == pytest.approx(0.85)
    assert case.flagged
    assert case.txn_id == -1
    assert list(model.features.columns) == ["amount", "log_amount", "step", "type_TRANSFER"]
    assert "nameOrig" not in model.features and "nameDest" not in model.features


def test_time_split_keeps_later_steps_out_of_training():
    frame = pd.DataFrame({"step": [1, 2, 3, 4, 5], "isFraud": [0, 0, 0, 1, 1]})

    train, test = time_split(frame, train_fraction=0.8)

    assert train["step"].max() < test["step"].min()
    assert train.index.tolist() == [0, 1, 2, 3]
    assert test.index.tolist() == [4]


def test_three_way_time_split_reserves_a_later_validation_and_test_period():
    frame = pd.DataFrame({"step": range(1, 101), "isFraud": [0, 1] * 50})

    train, validation, test = time_split_train_validation_test(frame)

    assert train["step"].max() < validation["step"].min()
    assert validation["step"].max() < test["step"].min()
    assert train["step"].max() == 64
    assert validation["step"].max() == 80


def test_threshold_selection_maximizes_validation_recall_at_precision_floor():
    threshold = select_threshold_min_precision(
        np.array([0, 1, 0, 1, 1]),
        np.array([0.1, 0.4, 0.5, 0.6, 0.9]),
        min_precision=0.8,
    )

    assert threshold == pytest.approx(0.6)


def test_threshold_selection_fails_when_precision_floor_is_unattainable():
    with pytest.raises(ValueError, match="No validation threshold"):
        select_threshold_min_precision([0, 0, 1], [0.9, 0.8, 0.1], min_precision=0.8)


def test_evaluate_reports_required_metrics_at_configured_threshold():
    result = evaluate(
        FixedProbabilityModel(),
        pd.DataFrame(index=range(4)),
        np.array([0, 1, 1, 0]),
        threshold=0.5,
    )

    assert set(result) == {"pr_auc", "recall", "precision", "f1", "mcc", "roc_auc"}
    assert result["recall"] == 1.0
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(0.8)


def test_evaluate_rejects_threshold_outside_probability_range():
    with pytest.raises(ValueError, match="threshold"):
        evaluate(FixedProbabilityModel(), pd.DataFrame(index=range(4)), [0, 1, 1, 0], 1.1)


def test_mlp_comparison_returns_time_holdout_metrics():
    frame = pd.DataFrame({
        "step": range(1, 101),
        "type": ["CASH_OUT" if step % 2 else "PAYMENT" for step in range(1, 101)],
        "amount": [float(step * 10) for step in range(1, 101)],
        "isFraud": [int(step % 10 == 0) for step in range(1, 101)],
    })

    with pytest.warns(ConvergenceWarning):
        model, threshold, metrics = run_mlp_comparison(
            frame,
            threshold=0.5,
            random_seed=42,
            max_iter=5,
        )

    assert hasattr(model, "predict_proba")
    assert threshold == 0.5
    assert set(metrics) == {"pr_auc", "recall", "precision", "f1", "mcc", "roc_auc"}
