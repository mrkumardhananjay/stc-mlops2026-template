"""Register the best tuned model as ai4i-clf, give it the alias champion and score five test rows.

usage: MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python src/register.py
Reads the run id from reports/tune_best.json and writes reports/champion_scores.csv.
"""
import json
import pathlib

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient

from features import TARGET
from train import set_tracking

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main() -> None:
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    name = params["mlflow"]["model_name"]
    set_tracking(params["mlflow"]["experiment"])
    best = json.loads((REPORTS / "tune_best.json").read_text())

    version = mlflow.register_model(best["model_uri"], name)
    client = MlflowClient()
    client.set_registered_model_alias(name, "champion", version.version)
    client.set_model_version_tag(name, version.version, "best_cv_recall", str(best["best_cv_recall"]))
    print(f"Registered {name} version {version.version} with alias champion")

    champion = mlflow.pyfunc.load_model(f"models:/{name}@champion")
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    rows = test.drop(columns=TARGET).head(5)
    scores = rows.copy()
    scores["predicted failure"] = champion.predict(rows)
    scores["actual failure"] = test[TARGET].head(5).values
    scores.to_csv(REPORTS / "champion_scores.csv", index=False)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
