"""Code layer: unit tests for the feature preparation function."""
import pandas as pd

from features import FEATURES, IDS, LEAKY, make_features


def test_code_make_features_drops_ids_and_leaky_columns(raw):
    out = make_features(raw.head(50))
    assert list(out.columns) == FEATURES
    assert not set(IDS + LEAKY + ["Machine failure"]) & set(out.columns)


def test_code_type_is_encoded_as_0_1_2():
    rows = pd.DataFrame({"UDI": [1, 2, 3], "Product ID": ["L1", "M2", "H3"], "Type": ["L", "M", "H"],
                         "Air temperature [K]": [300.0] * 3, "Process temperature [K]": [310.0] * 3,
                         "Rotational speed [rpm]": [1500] * 3, "Torque [Nm]": [40.0] * 3,
                         "Tool wear [min]": [100] * 3})
    assert make_features(rows)["Type"].tolist() == [0, 1, 2]
