"""Load the AI4I 2020 data and build the feature table and the target."""
import pathlib

import pandas as pd


def load(cfg: dict, base: pathlib.Path) -> tuple[pd.DataFrame, pd.Series]:
    path = (base / cfg["data"]["path"]).resolve()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python get_data.py")
    df = pd.read_csv(path, encoding="utf-8-sig")
    X = df[cfg["data"]["features"]].copy()
    X["Type"] = X["Type"].map(cfg["data"]["type_codes"])
    if X["Type"].isna().any():
        raise ValueError("Type contains values outside the configured codes")
    y = df[cfg["data"]["target"]]
    return X, y
