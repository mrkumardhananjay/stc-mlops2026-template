"""Data layer: schema and range checks on the processed train and test files."""
import pandas as pd

from features import FEATURES, TARGET

RANGES = {
    "Type": (0, 2),
    "Air temperature [K]": (295, 305),
    "Process temperature [K]": (305, 315),
    "Rotational speed [rpm]": (1000, 3000),
    "Torque [Nm]": (0, 100),
    "Tool wear [min]": (0, 300),
}


def test_data_processed_schema(train_df, test_df):
    for df in (train_df, test_df):
        assert list(df.columns) == FEATURES + [TARGET]
        assert df.notna().all().all()
        assert set(df[TARGET].unique()) <= {0, 1}


def test_data_processed_ranges(train_df, test_df):
    both = pd.concat([train_df, test_df])
    for col, (low, high) in RANGES.items():
        assert both[col].between(low, high).all(), col


def test_data_split_keeps_failure_rate(train_df, test_df):
    assert abs(train_df[TARGET].mean() - test_df[TARGET].mean()) < 0.005
