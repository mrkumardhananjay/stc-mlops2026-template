"""Feature preparation shared by training, the registry check and the tests."""
import pandas as pd

TARGET = "Machine failure"
# Failure mode columns describe the failure itself: using them as features is target leakage.
LEAKY = ["TWF", "HDF", "PWF", "OSF", "RNF"]
IDS = ["UDI", "Product ID"]
TYPE_CODES = {"L": 0, "M": 1, "H": 2}
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw AI4I rows into model features: drop identifiers and leaky columns, encode Type."""
    out = df.drop(columns=[c for c in IDS + LEAKY + [TARGET] if c in df.columns]).copy()
    out["Type"] = out["Type"].map(TYPE_CODES)
    return out[FEATURES]
