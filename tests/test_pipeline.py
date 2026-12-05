import numpy as np
import pytest

from data import NUM_FEATURES, SPACE_NEEDLE, haversine_miles
from modeling import ablation, fit_models, metrics, model_inputs, split
from statistics_eval import (
    bootstrap, coefficient_inference, error_by_segment, interval_bounds, interval_coverage, vif_table,
)


def test_cleaning_removes_implausible_rows(dataset):
    df, removed = dataset
    assert removed == 2
    assert df["bedrooms"].max() < 33 and (df["bathrooms"] > 0).all()


def test_haversine_known_distances():
    assert haversine_miles(*SPACE_NEEDLE, *SPACE_NEEDLE) == pytest.approx(0)
    # Space Needle -> downtown Bellevue is about 6.9 miles in a straight line
    assert haversine_miles(*SPACE_NEEDLE, 47.6101, -122.2015) == pytest.approx(6.9, abs=0.5)


def test_engineered_features(dataset):
    df, _ = dataset
    assert set(NUM_FEATURES) <= set(df.columns)
    assert (df["house_age"] >= 0).all() and (df["years_since_update"] <= df["house_age"]).all()
    assert df.loc[df["yr_renovated"] > 0, "renovated"].eq(1).all()


def test_metrics_perfect_prediction():
    y = np.array([100.0, 200.0, 300.0])
    m = metrics(y, y)
    assert m["R2"] == 1 and m["MAE"] == 0 and m["RMSE"] == 0


@pytest.fixture(scope="module")
def fitted(dataset):
    df, _ = dataset
    train, test = split(df)
    models, searches = fit_models(train, ridge_alphas=[0.01, 1.0], lasso_alphas=[1e-4, 1e-3])
    return train, test, models


def test_full_model_beats_baseline(fitted):
    _, test, models = fitted
    scores = {n: metrics(test["price"], m.predict(model_inputs(n, test)))["RMSE"] for n, m in models.items()}
    assert scores["Linear"] < scores["Baseline (sqft_living)"]
    assert all(np.isfinite(v) for v in scores.values())


def test_ablation_has_all_steps(dataset):
    df, _ = dataset
    train, test = split(df)
    abl = ablation(train, test)
    assert len(abl) == 5
    assert abl["R2"].iloc[-1] > abl["R2"].iloc[0]


def test_bootstrap_ci_contains_point_estimate(fitted):
    _, test, models = fitted
    preds = {n: m.predict(model_inputs(n, test)) for n, m in models.items()}
    ci, diffs = bootstrap(test["price"], preds, n_boot=200, pairs=[("Linear", "Baseline (sqft_living)")])
    point = metrics(test["price"], preds["Linear"])["RMSE"]
    row = ci[(ci["model"] == "Linear") & (ci["metric"] == "RMSE")].iloc[0]
    assert row["ci_low"] <= point <= row["ci_high"]
    assert diffs.iloc[0]["ci_high"] < 0  # full model clearly better than baseline


def test_prediction_interval_coverage():
    rng = np.random.default_rng(1)
    resid = rng.normal(0, 0.2, 20_000)
    bounds = interval_bounds(resid[:10_000])
    pred = np.full(10_000, 100_000.0)
    actual = pred * np.exp(resid[10_000:])
    cov = interval_coverage(actual, pred, bounds)
    assert cov[0.8] == pytest.approx(0.8, abs=0.02)
    assert cov[0.95] == pytest.approx(0.95, abs=0.01)
    seg = error_by_segment(actual, pred * rng.uniform(0.99, 1.01, 10_000), bounds[0.8])
    assert len(seg) == 5 and seg["n"].sum() == 10_000


def test_vif_flags_collinear_features(dataset):
    df, _ = dataset
    vif = vif_table(df, ["house_age", "years_since_update", "grade"]).set_index("feature")["VIF"]
    assert vif["house_age"] > 5 and vif["grade"] < 2


def test_coefficient_inference_recovers_size_effect(dataset):
    df, _ = dataset
    effects, _ = coefficient_inference(df, NUM_FEATURES)
    size = effects.set_index("feature").loc["log_sqft_living"]
    assert size["effect_pct"] > 0 and size["p_value"] < 0.001
