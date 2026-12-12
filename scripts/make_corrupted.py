"""Make a corrupted copy of the raw data to show that the validate stage stops bad data.

usage: python scripts/make_corrupted.py  ->  data/corrupted/ai4i2020_corrupted.csv
Sets 50 torque values to -1 and blanks 20 Type values, at rows chosen with a fixed seed.
"""
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ai4i2020.csv"
OUT = ROOT / "data" / "corrupted" / "ai4i2020_corrupted.csv"


def main() -> None:
    df = pd.read_csv(RAW, encoding="utf-8-sig")
    rng = np.random.default_rng(7)
    torque_rows = rng.choice(len(df), size=50, replace=False)
    type_rows = rng.choice(len(df), size=20, replace=False)
    df.loc[torque_rows, "Torque [Nm]"] = -1
    df.loc[type_rows, "Type"] = np.nan
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT.relative_to(ROOT)}: 50 torque values set to -1, 20 Type values blanked")


if __name__ == "__main__":
    main()
