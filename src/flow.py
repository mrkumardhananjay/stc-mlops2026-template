"""Prefect flow: validate the raw data, prepare the split, tune and train, register the champion.

usage: MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python src/flow.py
"""
import pathlib
import subprocess
import sys

from prefect import flow, get_run_logger, task

ROOT = pathlib.Path(__file__).resolve().parents[1]


def run_step(script: str) -> str:
    result = subprocess.run([sys.executable, f"src/{script}"], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{script} failed:\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}")
    return result.stdout


@task(name="validate")
def validate() -> None:
    out = run_step("validate.py")
    get_run_logger().info(out.strip().splitlines()[-1])


@task(name="prepare")
def prepare() -> None:
    get_run_logger().info(run_step("prepare.py").strip())


@task(name="train")
def train() -> None:
    out = run_step("tune.py")
    get_run_logger().info("Optuna search and refit finished:\n" + out.strip())


@task(name="register")
def register() -> None:
    get_run_logger().info(run_step("register.py").strip())


@flow(name="ai4i-train-and-register")
def pipeline() -> None:
    validate()
    prepare()
    train()
    register()


if __name__ == "__main__":
    pipeline()
