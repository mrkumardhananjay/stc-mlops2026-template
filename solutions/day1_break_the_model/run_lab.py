"""G01 Break the Model: train once, break the inputs four ways, and see which checks notice.

Usage (from this folder):
    python get_data.py
    python run_lab.py                 # uses config.yaml
    python run_lab.py --config other.yaml
Outputs go to work/: results.csv, range_check.csv, batch_check.txt
"""
import argparse
import pathlib

import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src import breaks, checks, data

HERE = pathlib.Path(__file__).resolve().parent


def evaluate(model, name: str, X_eval: pd.DataFrame, y_true: pd.Series) -> dict:
    pred = model.predict(X_eval)
    return {
        "scenario": name,
        "recall": round(recall_score(y_true, pred), 3),
        "precision": round(precision_score(y_true, pred, zero_division=0), 3),
        "F1": round(f1_score(y_true, pred), 3),
        "alarms raised": int(pred.sum()),
        "real failures": int(y_true.sum()),
    }


def main(config_path: pathlib.Path) -> None:
    cfg = yaml.safe_load(config_path.read_text())
    out_dir = HERE / cfg["output_dir"]
    out_dir.mkdir(exist_ok=True)

    X, y = data.load(cfg, HERE)
    print(f"Rows: {len(X)}, failure rate: {y.mean():.2%} "
          f"(always predicting 'no failure' would be {1 - y.mean():.1%} accurate)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["split"]["test_size"], stratify=y, random_state=cfg["split"]["seed"])

    m = cfg["model"]
    model = RandomForestClassifier(n_estimators=m["n_estimators"], class_weight=m["class_weight"],
                                   random_state=m["seed"], n_jobs=-1)
    model.fit(X_train, y_train)

    scenarios = {"clean test data": X_test, **breaks.apply_all(X_test, cfg)}

    # 1. What the model does on each scenario. It never raises an error.
    results = pd.DataFrame([evaluate(model, name, Xs, y_test) for name, Xs in scenarios.items()])
    results.to_csv(out_dir / "results.csv", index=False)
    print("\nModel results (no retraining):")
    print(results.to_string(index=False))

    # 2. Row by row range check.
    ranges = pd.DataFrame({name: checks.range_check(Xs, X_train) for name, Xs in scenarios.items()})
    ranges.to_csv(out_dir / "range_check.csv")
    print("\nShare of rows outside the training range:")
    print(ranges.to_string())

    # 3. Batch check: mean only (the lab's starting point), then mean plus spread (the extension).
    lines = []
    for label, spread in [("mean check only", False), ("mean and spread check", True)]:
        lines.append(f"\nBatch check, {label}:")
        for name, Xs in scenarios.items():
            alarms = checks.batch_check(Xs, X_train, cfg, check_spread=spread)
            lines.append(f"  {name:28s} -> {'; '.join(alarms) if alarms else 'OK'}")
    report = "\n".join(lines)
    (out_dir / "batch_check.txt").write_text(report.strip() + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "config.yaml"))
    main(pathlib.Path(parser.parse_args().config))
