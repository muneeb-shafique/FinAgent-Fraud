"""Leakage-safe, deterministic feature engineering for PaySim transactions."""

import numpy as np
import pandas as pd

DROP = {"oldbalanceOrg", "newbalanceOrig", "isFlaggedFraud", "nameOrig", "nameDest", "isFraud"}


def build_features(df):
    """Return numeric features, excluding outcome, balances and account identifiers."""
    numeric = [name for name in ("step", "amount") if name in df]
    result = df[numeric].copy()
    if "amount" in result:
        result["log_amount"] = np.log1p(result["amount"].clip(lower=0))
    if "type" in df:
        result = pd.concat([result, pd.get_dummies(df["type"], prefix="type", dtype=float)], axis=1)
    return result.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0)
