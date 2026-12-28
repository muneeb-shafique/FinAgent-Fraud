"""A reproducible MLP baseline evaluated on the same chronological split."""

from __future__ import annotations

from typing import Any

from ..config import env
from .data import load_data, time_split_train_validation_test
from .evaluate import evaluate, select_threshold_min_precision
from .features import build_features


def run_mlp_comparison(
    frame=None,
    *,
    development_fraction: float = 0.8,
    validation_share: float = 0.2,
    min_validation_precision: float = 0.8,
    threshold: float | None = None,
    random_seed: int | None = None,
    max_iter: int = 100,
) -> tuple[Any, float, dict[str, float]]:
    """Train an MLP baseline, select its threshold on validation, and score test."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if frame is None:
        frame = load_data()
    if not 0 < development_fraction < 1 or not 0 < validation_share < 1:
        raise ValueError("development_fraction and validation_share must be in (0, 1)")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")

    train_fraction = development_fraction * (1 - validation_share)
    validation_fraction = development_fraction - train_fraction
    train, validation, test = time_split_train_validation_test(
        frame, train_fraction, validation_fraction
    )
    x_train = build_features(train)
    x_validation = build_features(validation)
    x_test = build_features(test)
    columns = sorted(set(x_train.columns) | set(x_validation.columns) | set(x_test.columns))
    x_train = x_train.reindex(columns=columns, fill_value=0)
    x_validation = x_validation.reindex(columns=columns, fill_value=0)
    x_test = x_test.reindex(columns=columns, fill_value=0)

    seed = random_seed if random_seed is not None else int(env("RANDOM_SEED", "42"))
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            max_iter=max_iter,
            random_state=seed,
            early_stopping=False,
        ),
    )
    model.fit(x_train, train["isFraud"].astype(int))

    if threshold is None:
        validation_scores = model.predict_proba(x_validation)[:, 1]
        threshold = select_threshold_min_precision(
            validation["isFraud"].astype(int),
            validation_scores,
            min_validation_precision,
        )
    metrics = evaluate(model, x_test, test["isFraud"].astype(int), threshold=threshold)
    return model, float(threshold), metrics


def main() -> None:
    """Print MLP comparison metrics without saving or replacing the XGBoost model."""
    _, threshold, metrics = run_mlp_comparison()
    print(f"MLP time-holdout threshold: {threshold:.6f}")
    print("MLP time-holdout metrics:", metrics)


if __name__ == "__main__":
    main()
