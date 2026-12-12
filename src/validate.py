"""Validate a raw AI4I CSV against data_contract.yaml with Great Expectations.

usage: python src/validate.py [path/to/file.csv]
Builds one expectation suite from the contract, prints a pass or fail line per expectation,
writes reports/validation.json and exits with code 1 if any expectation fails.
"""
import json
import pathlib
import sys

import great_expectations as gx
import great_expectations.expectations as gxe
import pandas as pd
import yaml
from great_expectations.data_context.types.base import ProgressBarsConfig

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data" / "raw" / "ai4i2020.csv"
REPORT = ROOT / "reports" / "validation.json"


def build_expectations(contract: dict) -> list:
    cols = contract["columns"]
    exps = [gxe.ExpectTableColumnsToMatchSet(column_set=list(cols), exact_match=True),
            gxe.ExpectTableRowCountToBeBetween(min_value=contract["row_count"]["min"])]
    for name, rule in cols.items():
        if not rule.get("nullable", True):
            exps.append(gxe.ExpectColumnValuesToNotBeNull(column=name))
        if "allowed" in rule:
            exps.append(gxe.ExpectColumnValuesToBeInSet(column=name, value_set=rule["allowed"]))
        if "min" in rule or "max" in rule:
            exps.append(gxe.ExpectColumnValuesToBeBetween(column=name, min_value=rule.get("min"),
                                                         max_value=rule.get("max")))
        if rule.get("unique"):
            exps.append(gxe.ExpectColumnValuesToBeUnique(column=name))
        if "regex" in rule:
            exps.append(gxe.ExpectColumnValuesToMatchRegex(column=name, regex=rule["regex"]))
    return exps


def main(path: pathlib.Path) -> None:
    contract = yaml.safe_load((ROOT / "data_contract.yaml").read_text())
    df = pd.read_csv(path, encoding="utf-8-sig")

    context = gx.get_context(mode="ephemeral")
    context.variables.progress_bars = ProgressBarsConfig(globally=False)
    batch = (context.data_sources.add_pandas("ai4i")
             .add_dataframe_asset("raw")
             .add_batch_definition_whole_dataframe("whole")
             .get_batch(batch_parameters={"dataframe": df}))
    suite = context.suites.add(gx.ExpectationSuite(name="ai4i_contract"))
    for exp in build_expectations(contract):
        suite.add_expectation(exp)
    result = batch.validate(suite)

    rows = []
    for r in result.results:
        cfg = r.expectation_config
        unexpected = r.result.get("unexpected_count")
        rows.append({"expectation": cfg.type, "column": cfg.kwargs.get("column", "(table)"),
                     "success": bool(r.success), "unexpected_count": unexpected})
        flag = "PASS" if r.success else "FAIL"
        extra = f" ({unexpected} unexpected)" if unexpected else ""
        print(f"{flag}  {cfg.type}  {cfg.kwargs.get('column', '(table)')}{extra}")

    failed = sum(not r["success"] for r in rows)
    summary = {"file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
               "rows": len(df), "expectations": len(rows), "failed": failed, "results": rows}
    if path.resolve() == DEFAULT.resolve():
        REPORT.parent.mkdir(exist_ok=True)
        REPORT.write_text(json.dumps(summary, indent=2))
    if failed:
        print(f"VALIDATION FAILED: {failed} of {len(rows)} expectations failed on {len(df)} rows")
        sys.exit(1)
    print(f"Validation passed: {len(rows)} expectations on {len(df)} rows")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT)
