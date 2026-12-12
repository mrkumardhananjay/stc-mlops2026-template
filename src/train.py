"""Train a baseline failure classifier and log it to MLflow.

usage: python src/train.py
Logs parameters, accuracy, F1 and recall on the failure class, the confusion matrix as an
artefact, and the DVC data version (md5 of data/raw/ai4i2020.csv from dvc.lock) as a tag.
Also writes metrics.json and reports/class_balance.csv for DVC.
"""
import json
import os
import pathlib

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
TARGET = "Machine failure"
RAW_PATH = "data/raw/ai4i2020.csv"


def data_md5() -> str:
    """md5 of the raw data as recorded by DVC: dvc.lock first, then the .dvc file."""
    lock = ROOT / "dvc.lock"
    if lock.exists():
        stages = yaml.safe_load(lock.read_text()).get("stages", {})
        for stage in stages.values():
            for dep in stage.get("deps", []):
                if dep.get("path") == RAW_PATH:
                    return dep["md5"]
    dvc_file = ROOT / (RAW_PATH + ".dvc")
    return yaml.safe_load(dvc_file.read_text())["outs"][0]["md5"]


def set_tracking(experiment: str) -> None:
    """Use the MLflow server in MLFLOW_TRACKING_URI if set, else a local SQLite file."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    if uri.startswith("sqlite") and mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(experiment)


def main() -> None:
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    p = params["train"]
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    X_tr, y_tr = train.drop(columns=TARGET), train[TARGET]
    X_te, y_te = test.drop(columns=TARGET), test[TARGET]

    if p["model"] == "logistic_regression":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    else:
        model = RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                       class_weight="balanced", random_state=p["seed"], n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    metrics = {
        "accuracy": round(accuracy_score(y_te, pred), 4),
        "f1": round(f1_score(y_te, pred), 4),
        "recall_failure": round(recall_score(y_te, pred), 4),
        "precision_failure": round(precision_score(y_te, pred, zero_division=0), 4),
    }

    REPORTS.mkdir(exist_ok=True)
    balance = pd.DataFrame({
        "set": ["train", "test"],
        "no failure (0)": [int((y_tr == 0).sum()), int((y_te == 0).sum())],
        "failure (1)": [int((y_tr == 1).sum()), int((y_te == 1).sum())],
    })
    balance["failure rate"] = (balance["failure (1)"] / (balance["no failure (0)"] + balance["failure (1)"])).round(4)
    balance.to_csv(REPORTS / "class_balance.csv", index=False)

    cm = confusion_matrix(y_te, pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(cm, display_labels=["no failure", "failure"]).plot(ax=ax, colorbar=False, cmap="Greys")
    ax.set_title("Baseline confusion matrix (test set)")
    fig.tight_layout()
    cm_path = REPORTS / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    set_tracking(params["mlflow"]["experiment"])
    with mlflow.start_run(run_name=f"baseline_{p['model']}") as run:
        mlflow.log_params({"model": p["model"], "n_estimators": p["n_estimators"],
                           "max_depth": p["max_depth"], "seed": p["seed"],
                           "class_weight": "balanced", "test_size": params["prepare"]["test_size"]})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(cm_path))
        mlflow.set_tag("dvc_data_md5", data_md5())
        mlflow.set_tag("dataset", RAW_PATH)
        run_id = run.info.run_id

    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({**metrics, "mlflow_run_id": run_id, "dvc_data_md5": data_md5()}, indent=2))


if __name__ == "__main__":
    main()
