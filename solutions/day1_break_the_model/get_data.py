"""Download the AI4I 2020 Predictive Maintenance Dataset and verify it.

Source: UCI Machine Learning Repository, dataset 601, licence CC BY 4.0.
Usage (from this folder):  python get_data.py
"""
import io
import pathlib
import sys
import urllib.request
import zipfile

import pandas as pd
import yaml

HERE = pathlib.Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
EXPECTED_ROWS = 10000
EXPECTED_COLUMNS = [
    "UDI", "Product ID", "Type", "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]", "Machine failure",
    "TWF", "HDF", "PWF", "OSF", "RNF",
]


def main() -> None:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    out = (HERE / cfg["data"]["path"]).resolve()
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        out.write_bytes(archive.read("ai4i2020.csv"))

    df = pd.read_csv(out, encoding="utf-8-sig")
    problems = []
    if len(df) != EXPECTED_ROWS:
        problems.append(f"expected {EXPECTED_ROWS} rows, found {len(df)}")
    if list(df.columns) != EXPECTED_COLUMNS:
        problems.append(f"unexpected columns: {list(df.columns)}")
    if problems:
        sys.exit("Dataset check failed: " + "; ".join(problems))
    print(f"Dataset ready: {out} ({len(df)} rows, failure rate {df['Machine failure'].mean():.2%})")


if __name__ == "__main__":
    main()
