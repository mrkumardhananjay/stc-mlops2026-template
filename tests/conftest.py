"""Shared fixtures: raw data, processed split and a model trained with the params.yaml settings."""
import pathlib
import sys

import pandas as pd
import pytest
import yaml
from sklearn.ensemble import RandomForestClassifier

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import TARGET  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return pd.read_csv(ROOT / "data" / "raw" / "ai4i2020.csv", encoding="utf-8-sig")


@pytest.fixture(scope="session")
def train_df():
    return pd.read_csv(ROOT / "data" / "processed" / "train.csv")


@pytest.fixture(scope="session")
def test_df():
    return pd.read_csv(ROOT / "data" / "processed" / "test.csv")


@pytest.fixture(scope="session")
def model(train_df):
    p = yaml.safe_load((ROOT / "params.yaml").read_text())["train"]
    clf = RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                 class_weight="balanced", random_state=p["seed"], n_jobs=-1)
    return clf.fit(train_df.drop(columns=TARGET), train_df[TARGET])
