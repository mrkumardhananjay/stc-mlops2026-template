"""Optuna search over two model families, logged as nested MLflow runs.

usage: MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python src/tune.py
Each trial is scored by cross validated recall on the failure class; trials whose precision
falls below the minimum in params.yaml are marked infeasible. The best trial is refit on the
full training set, evaluated on the test set and logged with its model. The parent run id is
written to reports/tune_best.json for src/register.py.
"""
import json
import pathlib

import matplotlib.pyplot as plt
import mlflow
import optuna
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from features import TARGET
from train import data_md5, set_tracking

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
# skops types used by each model family; both models are trained in this script, so they are trusted.
TRUSTED_TYPES = {
    "random_forest": ["sklearn.tree._tree.Tree"],
    "hist_gradient_boosting": ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
}


def suggest_params(trial: optuna.Trial) -> dict:
    family = trial.suggest_categorical("model", ["random_forest", "hist_gradient_boosting"])
    if family == "random_forest":
        return {
            "model": family,
            "n_estimators": trial.suggest_int("rf_n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("rf_max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("rf_min_samples_leaf", 1, 10),
            "class_weight": trial.suggest_categorical("rf_class_weight", ["balanced", "balanced_subsample", "none"]),
        }
    return {
        "model": family,
        "learning_rate": trial.suggest_float("hgb_learning_rate", 0.02, 0.3, log=True),
        "max_iter": trial.suggest_int("hgb_max_iter", 100, 500, step=50),
        "max_depth": trial.suggest_int("hgb_max_depth", 3, 10),
        "min_samples_leaf": trial.suggest_int("hgb_min_samples_leaf", 5, 50),
        "class_weight": trial.suggest_categorical("hgb_class_weight", ["balanced", "none"]),
    }


def build_model(p: dict, seed: int):
    weight = None if p["class_weight"] == "none" else p["class_weight"]
    if p["model"] == "random_forest":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                      min_samples_leaf=p["min_samples_leaf"], class_weight=weight,
                                      random_state=seed, n_jobs=-1)
    return HistGradientBoostingClassifier(learning_rate=p["learning_rate"], max_iter=p["max_iter"],
                                          max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                          class_weight=weight, random_state=seed)


def main() -> None:
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    cfg = params["tune"]
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    X, y = train.drop(columns=TARGET), train[TARGET]
    X_te, y_te = test.drop(columns=TARGET), test[TARGET]
    folds = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])

    set_tracking(params["mlflow"]["experiment"])
    records = []
    with mlflow.start_run(run_name="optuna_search") as parent:
        mlflow.set_tag("dvc_data_md5", data_md5())
        mlflow.log_params({"n_trials": cfg["n_trials"], "cv_folds": cfg["cv_folds"],
                           "min_precision": cfg["min_precision"], "objective": "cv recall on failure class"})

        def objective(trial: optuna.Trial) -> float:
            p = suggest_params(trial)
            pred = cross_val_predict(build_model(p, cfg["seed"]), X, y, cv=folds)
            rec, prec = recall_score(y, pred), precision_score(y, pred, zero_division=0)
            feasible = prec >= cfg["min_precision"]
            with mlflow.start_run(run_name=f"trial_{trial.number:02d}", nested=True):
                mlflow.log_params(p)
                mlflow.log_metrics({"cv_recall": rec, "cv_precision": prec, "cv_f1": f1_score(y, pred)})
                mlflow.set_tag("feasible", str(feasible))
            records.append({"trial": trial.number, "model": p["model"], "cv_recall": rec,
                            "cv_precision": prec, "feasible": feasible})
            trial.set_user_attr("params", p)
            return rec if feasible else rec - 1.0

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
        study.optimize(objective, n_trials=cfg["n_trials"])

        best = study.best_trial.user_attrs["params"]
        model = build_model(best, cfg["seed"]).fit(X, y)
        pred = model.predict(X_te)
        test_metrics = {"test_recall": recall_score(y_te, pred), "test_precision": precision_score(y_te, pred),
                        "test_f1": f1_score(y_te, pred), "test_accuracy": accuracy_score(y_te, pred)}
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metrics({"best_cv_recall": study.best_value, **test_metrics})

        trials = pd.DataFrame(records)
        REPORTS.mkdir(exist_ok=True)
        trials.to_csv(REPORTS / "tune_trials.csv", index=False)
        fig, ax = plt.subplots(figsize=(5, 4))
        for family, marker in [("random_forest", "o"), ("hist_gradient_boosting", "s")]:
            t = trials[trials["model"] == family]
            ax.scatter(t["cv_precision"], t["cv_recall"], marker=marker, facecolors="none",
                       edgecolors="black", label=family)
        ax.axvline(cfg["min_precision"], color="grey", linestyle="--", linewidth=1)
        ax.set_xlabel("CV precision (failure class)")
        ax.set_ylabel("CV recall (failure class)")
        ax.set_title(f"Optuna search, {len(trials)} trials")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(REPORTS / "search_scatter.png", dpi=150)
        plt.close(fig)
        mlflow.log_artifact(str(REPORTS / "search_scatter.png"))
        mlflow.log_artifact(str(REPORTS / "tune_trials.csv"))

        signature = infer_signature(X_te, model.predict(X_te))
        info = mlflow.sklearn.log_model(model, name="model", signature=signature, input_example=X_te.head(5),
                                 skops_trusted_types=TRUSTED_TYPES[best["model"]])
        run_id = parent.info.run_id

    summary = {"run_id": run_id, "model_uri": info.model_uri, "best_trial": study.best_trial.number,
               "best_params": best, "best_cv_recall": round(study.best_value, 4),
               **{k: round(v, 4) for k, v in test_metrics.items()}}
    (REPORTS / "tune_best.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
