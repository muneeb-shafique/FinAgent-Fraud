"""Train a leakage-safe XGBoost classifier using a time-only holdout."""

import pickle

from ..config import env, load_config, path
from .data import load_data, time_split_train_validation_test
from .features import build_features
from .evaluate import evaluate, select_threshold_min_precision


def main():
    """Train and persist the detector bundle used by predict.py."""
    from xgboost import XGBClassifier

    config = load_config()
    frame = load_data()
    development_fraction = float(config["detector"].get("train_fraction", 0.8))
    validation_share = float(config["detector"].get("validation_share", 0.2))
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
    model = XGBClassifier(
        n_estimators=160, max_depth=6, learning_rate=.08, subsample=.85,
        colsample_bytree=.85, objective="binary:logistic", eval_metric="aucpr",
        random_state=int(env("RANDOM_SEED", "42")), n_jobs=-1,
    )
    model.fit(x_train, train["isFraud"].astype(int))
    threshold_setting = env("FLAG_THRESHOLD")
    if threshold_setting and threshold_setting.strip():
        threshold = float(threshold_setting)
        if not 0 <= threshold <= 1:
            raise ValueError("FLAG_THRESHOLD must be between 0 and 1")
        threshold_source = "environment override"
    else:
        min_precision = float(env("MIN_VALIDATION_PRECISION", "0.8"))
        validation_scores = model.predict_proba(x_validation)[:, 1]
        threshold = select_threshold_min_precision(
            validation["isFraud"].astype(int), validation_scores, min_precision
        )
        threshold_source = f"validation precision floor {min_precision:.3f}"
    print("Time-holdout metrics:", evaluate(
        model, x_test, test["isFraud"].astype(int), threshold=threshold
    ))
    print(
        f"Threshold {threshold:.6f} ({threshold_source}); "
        f"chronological split {len(train)}/{len(validation)}/{len(test)}"
    )
    model_dir = path(config["paths"]["models"])
    model_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / "xgb_model.pkl").open("wb") as file:
        pickle.dump({"model": model, "features": columns, "threshold": threshold}, file)
    print(f"Saved model: {model_dir / 'xgb_model.pkl'}")


if __name__ == "__main__":
    main()
