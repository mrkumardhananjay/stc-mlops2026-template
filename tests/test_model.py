"""Model layer: minimum performance, invariance and directional tests."""
from sklearn.metrics import recall_score

from features import TARGET, make_features

MIN_RECALL = 0.65
MAX_SHARE_LOWERED = 0.05


def test_model_minimum_recall_on_failures(model, test_df):
    pred = model.predict(test_df.drop(columns=TARGET))
    assert recall_score(test_df[TARGET], pred) >= MIN_RECALL


def test_model_invariant_to_udi_and_product_id(model, raw):
    rows = raw.sample(200, random_state=1)
    changed = rows.copy()
    changed["UDI"] = changed["UDI"] + 100000
    changed["Product ID"] = "L99999"
    assert (model.predict(make_features(rows)) == model.predict(make_features(changed))).all()


def test_model_more_torque_and_tool_wear_do_not_lower_failure_risk(model, test_df):
    rows = test_df.drop(columns=TARGET).sample(300, random_state=0)
    harder = rows.copy()
    harder["Torque [Nm]"] = (harder["Torque [Nm]"] + 10).clip(upper=76.6)
    harder["Tool wear [min]"] = (harder["Tool wear [min]"] + 50).clip(upper=253)
    before = model.predict_proba(rows)[:, 1]
    after = model.predict_proba(harder)[:, 1]
    assert after.mean() > before.mean()
    assert ((after - before) < -0.05).mean() <= MAX_SHARE_LOWERED
