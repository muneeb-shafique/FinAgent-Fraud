"""Load PaySim while excluding known target leakage fields from modeling."""

from ..config import env, load_config, path

LEAKAGE = {"oldbalanceOrg", "newbalanceOrig", "isFlaggedFraud", "nameOrig", "nameDest"}


def load_data():
    """Load configured PaySim CSV and return raw records for model preparation."""
    import pandas as pd

    config = load_config()
    csv_path = path(config["paths"]["raw_csv"])
    if not csv_path.is_file():
        raise FileNotFoundError(f"PaySim CSV not found: {csv_path}")
    sample = int(env("DATA_SAMPLE_SIZE", "500000"))
    frame = pd.read_csv(csv_path)
    if sample > 0 and len(frame) > sample:
        # Preserve timeline coverage with deterministic evenly spaced sampling.
        frame = frame.iloc[::max(1, len(frame) // sample)].head(sample).copy()
    return frame


def time_split(df, train_fraction: float = 0.8):
    """Split by `step` (time), NOT randomly."""
    if "step" not in df or not 0 < train_fraction < 1:
        raise ValueError("step column and train_fraction in (0, 1) are required")
    boundary = df["step"].quantile(train_fraction)
    train = df.loc[df["step"] <= boundary].copy()
    test = df.loc[df["step"] > boundary].copy()
    return train, test


def time_split_train_validation_test(
    df,
    train_fraction: float = 0.64,
    validation_fraction: float = 0.16,
):
    """Split chronologically into training, validation, and later test periods."""
    if (
        "step" not in df
        or train_fraction <= 0
        or validation_fraction <= 0
        or train_fraction + validation_fraction >= 1
    ):
        raise ValueError("step column and positive fractions summing to less than 1 are required")
    train_end = df["step"].quantile(train_fraction)
    validation_end = df["step"].quantile(train_fraction + validation_fraction)
    train = df.loc[df["step"] <= train_end].copy()
    validation = df.loc[(df["step"] > train_end) & (df["step"] <= validation_end)].copy()
    test = df.loc[df["step"] > validation_end].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("time split produced an empty training, validation, or test period")
    return train, validation, test
