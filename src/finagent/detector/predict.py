"""Load the trained detector and expose scored flagged cases."""

from __future__ import annotations

import pickle
import json
from functools import lru_cache
from collections.abc import Mapping
from typing import Any

import pandas as pd

from ..config import env, load_config, path
from ..schemas import DetectorOutput
from .data import load_data
from .explain import top_shap
from .features import build_features
from .features import DROP


@lru_cache(maxsize=1)
def _bundle():
    config = load_config()
    model_path = path(config["paths"]["models"]) / "xgb_model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained detector is missing: {model_path}; run python -m finagent.detector.train")
    with model_path.open("rb") as file:
        loaded = pickle.load(file)
    if isinstance(loaded, dict) and "model" in loaded:
        model, features = loaded["model"], list(loaded["features"])
        threshold = float(loaded.get("threshold", 0.5))
    else:
        model, features = loaded, list(getattr(loaded, "feature_names_in_", []))
        threshold = 0.5
    leaked = sorted(set(features) & DROP)
    if leaked:
        raise RuntimeError(f"Detector model uses prohibited leakage features {leaked}; retrain with python -m finagent.detector.train")
    if not 0 <= threshold <= 1:
        raise RuntimeError(f"Detector bundle threshold must be between 0 and 1; found {threshold}")
    return model, features, threshold


@lru_cache(maxsize=1)
def _scored():
    model, columns, bundle_threshold = _bundle()
    config = load_config()
    processed_dir = path(config["paths"]["processed"])
    table_path = processed_dir / "scored_transactions.csv"
    metadata_path = processed_dir / "scored_transactions.json"
    threshold = _flag_threshold(bundle_threshold)
    model_path = path(config["paths"]["models"]) / "xgb_model.pkl"
    metadata = {}
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    fresh = (metadata.get("threshold") == threshold
             and metadata.get("model_mtime_ns") == model_path.stat().st_mtime_ns)
    if table_path.is_file() and fresh:
        table = pd.read_csv(table_path, index_col="txn_id")
        if {"_score", "_flagged"}.issubset(table.columns):
            return table
    frame = load_data()
    features = build_features(frame).reindex(columns=columns, fill_value=0)
    scores = model.predict_proba(features)[:, 1]
    scored = frame.copy()
    scored["_score"] = scores
    scored["_flagged"] = scores >= threshold
    processed_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(table_path, index_label="txn_id")
    metadata_path.write_text(json.dumps({"threshold": threshold, "model_mtime_ns": model_path.stat().st_mtime_ns}), encoding="utf-8")
    return scored


def _flag_threshold(bundle_threshold: float) -> float:
    threshold_setting = env("FLAG_THRESHOLD")
    threshold = (
        float(threshold_setting)
        if threshold_setting and threshold_setting.strip()
        else bundle_threshold
    )
    if not 0 <= threshold <= 1:
        raise ValueError("FLAG_THRESHOLD must be between 0 and 1")
    return threshold


def score_transaction(txn: Mapping[str, Any], txn_id: int) -> DetectorOutput:
    """Score one submitted PaySim-shaped transaction with the loaded detector."""
    if not isinstance(txn, Mapping):
        raise ValueError("Transaction must be an object")

    model, columns, bundle_threshold = _bundle()
    raw = dict(txn)
    encoded = build_features(pd.DataFrame([raw])).reindex(columns=columns, fill_value=0)
    score = float(model.predict_proba(encoded)[0, 1])
    return DetectorOutput(
        txn_id=txn_id,
        score=score,
        flagged=score >= _flag_threshold(bundle_threshold),
        top_shap=top_shap(model, encoded),
        txn=raw,
    )


def _output(row: pd.Series, model, columns: list[str]) -> DetectorOutput:
    raw = row.drop(labels=["_score", "_flagged"], errors="ignore").to_dict()
    raw = {key: (value.item() if hasattr(value, "item") else value) for key, value in raw.items()}
    encoded = build_features(pd.DataFrame([raw])).reindex(columns=columns, fill_value=0)
    return DetectorOutput(
        txn_id=int(row.name), score=float(row["_score"]), flagged=bool(row["_flagged"]),
        top_shap=top_shap(model, encoded), txn=raw,
    )


def get_flagged_cases(n: int = 20) -> list[DetectorOutput]:
    """Return up to n highest-scoring transactions above the configured threshold."""
    if n <= 0:
        return []
    model, columns, _ = _bundle()
    scored = _scored()
    selected = scored.loc[scored["_flagged"]].nlargest(n, "_score")
    return [_output(row, model, columns) for _, row in selected.iterrows()]


def get_case(txn_id: int) -> DetectorOutput:
    """Return a scored transaction by zero-based row index."""
    model, columns, _ = _bundle()
    scored = _scored()
    if txn_id not in scored.index:
        raise KeyError(f"Transaction {txn_id} not found")
    return _output(scored.loc[txn_id], model, columns)
