"""Four realistic input faults. Each returns a broken copy; the input is never changed."""
import numpy as np
import pandas as pd


def torque_drift(X: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = X.copy()
    out[spec["column"]] = out[spec["column"]] * spec["multiply"]
    return out


def unit_change(X: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = X.copy()
    out[spec["column"]] = out[spec["column"]] + spec["add"]
    return out


def dead_sensor(X: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = X.copy()
    out[spec["column"]] = spec["set_to"]
    return out


def noisy_sensor(X: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = X.copy()
    rng = np.random.default_rng(spec["seed"])
    factor = rng.uniform(spec["noise_low"], spec["noise_high"], len(out))
    out[spec["column"]] = out[spec["column"]] * factor
    return out


def apply_all(X: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    b = cfg["breaks"]
    return {
        "A. torque sensor +15%": torque_drift(X, b["A_torque_drift"]),
        "B. air temp in C, not K": unit_change(X, b["B_unit_change"]),
        "C. tool wear sensor dead": dead_sensor(X, b["C_dead_sensor"]),
        "D. noisy speed sensor": noisy_sensor(X, b["D_noisy_sensor"]),
    }
