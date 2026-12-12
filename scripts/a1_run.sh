#!/usr/bin/env bash
# Assignment 1, end to end: DVC setup, validation demo, pipeline run and MLflow baseline.
# usage (from the repository root): bash scripts/a1_run.sh
set -euo pipefail

echo "== 1. Repository and DVC setup =="
[ -f data/raw/ai4i2020.csv ] || python scripts/get_data.py
[ -d .dvc ] || dvc init
dvc add data/raw/ai4i2020.csv
dvc remote list | grep -q "^localstore" || dvc remote add -d localstore ../dvc-storage
dvc push

echo "== 3. Validation: clean data, then a corrupted copy =="
python src/validate.py data/raw/ai4i2020.csv
python scripts/make_corrupted.py
if python src/validate.py data/corrupted/ai4i2020_corrupted.csv; then
  echo "ERROR: corrupted data passed validation"; exit 1
else
  echo "As expected, the validate stage rejected the corrupted copy."
fi

echo "== 4. Pipeline =="
dvc repro
dvc dag
dvc push

echo "== 5. Baseline in MLflow =="
cat metrics.json
echo "Open the MLflow UI with: mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000"
