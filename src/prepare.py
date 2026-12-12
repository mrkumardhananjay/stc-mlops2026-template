"""Split the raw AI4I data into train and test sets (stratified on Machine failure).

usage: python src/prepare.py   ->  data/processed/train.csv, data/processed/test.csv
"""
import pathlib

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from features import TARGET, make_features

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ai4i2020.csv"
OUT = ROOT / "data" / "processed"


def main():
    p = yaml.safe_load((ROOT / "params.yaml").read_text())["prepare"]
    raw = pd.read_csv(RAW, encoding="utf-8-sig")
    df = make_features(raw)
    df[TARGET] = raw[TARGET]
    train, test = train_test_split(df, test_size=p["test_size"], random_state=p["seed"], stratify=df[TARGET])
    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)
    print(f"train={len(train)} test={len(test)} failure rate={df[TARGET].mean():.3%}")


if __name__ == "__main__":
    main()
