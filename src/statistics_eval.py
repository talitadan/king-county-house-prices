"""Statistical checks: bootstrap confidence intervals, multicollinearity, heteroscedasticity,
coefficient inference and empirical prediction intervals."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor


def _metric_arrays(y, pred):
    err = y - pred
    sse = (err ** 2).sum(axis=1)
    sst = ((y - y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    return {"R2": 1 - sse / sst, "MAE": np.abs(err).mean(axis=1), "RMSE": np.sqrt(sse / y.shape[1])}


def bootstrap(y_true, preds, n_boot=1000, seed=42, pairs=()):
    """Paired bootstrap over test rows.

    Every model is scored on the same resampled rows, so differences between models are paired.
    Returns (ci_table, diff_table).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=float)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    yb = y[idx]
    samples = {name: _metric_arrays(yb, np.asarray(p, dtype=float)[idx]) for name, p in preds.items()}

    ci_rows = []
    for name, m in samples.items():
        for metric, values in m.items():
            lo, hi = np.percentile(values, [2.5, 97.5])
            ci_rows.append({"model": name, "metric": metric, "ci_low": lo, "ci_high": hi})

    diff_rows = []
    for a, b in pairs:
        d = samples[a]["RMSE"] - samples[b]["RMSE"]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        diff_rows.append({"comparison": f"{a} - {b}", "rmse_diff_mean": d.mean(),
                          "ci_low": lo, "ci_high": hi, "p_value": max(p, 1 / n_boot)})
    return pd.DataFrame(ci_rows), pd.DataFrame(diff_rows)


def vif_table(df, cols):
    X = sm.add_constant(df[cols].astype(float))
    vifs = [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]
    return pd.DataFrame({"feature": cols, "VIF": vifs}).sort_values("VIF", ascending=False, ignore_index=True)


def _design(df, num_cols, zip_dummies=True):
    X = (df[num_cols] - df[num_cols].mean()) / df[num_cols].std()
    if zip_dummies:
        X = pd.concat([X, pd.get_dummies(df["zipcode"], prefix="zip", drop_first=True, dtype=float)], axis=1)
    return sm.add_constant(X)


def heteroscedasticity(df, num_cols):
    """Breusch-Pagan test of OLS residuals with price vs log(price) as target."""
    X = _design(df, num_cols, zip_dummies=False)
    out = {}
    for label, target in [("price", df["price"]), ("log_price", np.log(df["price"]))]:
        resid = sm.OLS(target.values, X).fit().resid
        lm, lm_p, _, _ = het_breuschpagan(resid, X)
        out[label] = {"lm_stat": float(lm), "p_value": float(lm_p)}
    return out


def coefficient_inference(df, num_cols):
    """OLS on log(price) with standardized numeric features, zip-code fixed effects and HC3 errors.

    Returns the % change in price per +1 SD of each numeric feature with a 95% CI.
    """
    X = _design(df, num_cols)
    fit = sm.OLS(np.log(df["price"]).values, X).fit(cov_type="HC3")
    ci = fit.conf_int().loc[num_cols]
    table = pd.DataFrame({
        "feature": num_cols,
        "effect_pct": (np.exp(fit.params[num_cols]) - 1) * 100,
        "ci_low_pct": (np.exp(ci[0]) - 1) * 100,
        "ci_high_pct": (np.exp(ci[1]) - 1) * 100,
        "p_value": fit.pvalues[num_cols],
    })
    return table.reindex(table["effect_pct"].abs().sort_values(ascending=False).index).reset_index(drop=True), fit


def interval_bounds(oof_log_residuals, levels=(0.8, 0.95)):
    """Empirical prediction-interval multipliers from out-of-fold residuals on the log scale."""
    r = np.asarray(oof_log_residuals)
    return {lvl: (float(np.exp(np.quantile(r, (1 - lvl) / 2))), float(np.exp(np.quantile(r, 1 - (1 - lvl) / 2))))
            for lvl in levels}


def interval_coverage(y_true, pred, bounds):
    y, p = np.asarray(y_true), np.asarray(pred)
    return {lvl: float(((y >= p * lo) & (y <= p * hi)).mean()) for lvl, (lo, hi) in bounds.items()}


def error_by_segment(y_true, pred, bounds80, n_bins=5):
    """Error and 80% interval coverage by quintile of *predicted* price (known at prediction time)."""
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(pred)})
    d["segment"] = pd.qcut(d["p"], n_bins, labels=[f"Q{i}" for i in range(1, n_bins + 1)])
    lo, hi = bounds80
    d["ae"] = (d["y"] - d["p"]).abs()
    d["ape"] = d["ae"] / d["y"] * 100
    d["covered"] = (d["y"] >= d["p"] * lo) & (d["y"] <= d["p"] * hi)
    return d.groupby("segment", observed=True).agg(
        pred_min=("p", "min"), pred_max=("p", "max"), n=("y", "size"),
        mae=("ae", "mean"), median_ape=("ape", "median"), coverage_80=("covered", "mean"),
    ).reset_index()
