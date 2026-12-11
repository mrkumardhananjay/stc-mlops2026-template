"""Checks that look at incoming data before the model sees it.

range_check: row by row, against the minimum and maximum seen in training.
batch_check: the whole batch against the training distribution. The mean test is the
starting point of the lab; the spread (standard deviation) test is the extension that
catches a noisy sensor whose readings are right on average.
"""
import pandas as pd


def range_check(X_new: pd.DataFrame, X_ref: pd.DataFrame) -> pd.Series:
    """Share of rows outside the training range, per feature."""
    lo, hi = X_ref.min(), X_ref.max()
    return ((X_new < lo) | (X_new > hi)).mean().round(3)


def batch_check(X_new: pd.DataFrame, X_ref: pd.DataFrame, cfg: dict,
                check_spread: bool = True) -> list[str]:
    """Alarm messages for the batch; an empty list means the batch looks like training data."""
    c = cfg["checks"]
    alarms = []
    for col in X_new.columns.drop("Type"):      # Type is a category, not a measurement
        ref_mean, ref_std = X_ref[col].mean(), X_ref[col].std()
        shift = abs(X_new[col].mean() - ref_mean) / ref_std
        if shift > c["max_mean_shift"]:
            alarms.append(f"{col}: mean moved by {shift:.2f} std")
        if check_spread:
            ratio = X_new[col].std() / ref_std
            if ratio < c["std_ratio_low"] or ratio > c["std_ratio_high"]:
                alarms.append(f"{col}: spread is {ratio:.2f} x training")
    return alarms
