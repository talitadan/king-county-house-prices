"""Runs the full analysis: models, statistics, figures, metrics.json and the README results section.

Usage: python src/run_analysis.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import cross_val_predict, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import NUM_FEATURES, ROOT, SPACE_NEEDLE, load_dataset  # noqa: E402
from modeling import ablation, cv_splitter, fit_models, metrics, model_inputs, split  # noqa: E402
from readme import update_readme  # noqa: E402
from statistics_eval import (  # noqa: E402
    bootstrap, coefficient_inference, error_by_segment, heteroscedasticity, interval_bounds,
    interval_coverage, vif_table,
)

FIG = ROOT / "outputs" / "figures"
BLUE, GREEN, RED, GREY, LIGHT = "#2F6690", "#3A7D44", "#C1440E", "#8C8C8C", "#9DB4C0"
MODEL_COLORS = {"Baseline (sqft_living)": GREY, "Linear": BLUE, "Ridge": GREEN, "Lasso": RED}
USD = mtick.StrMethodFormatter("${x:,.0f}")

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "axes.titleweight": "bold", "axes.titlesize": 12})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figures
def fig_price_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(df["price"], bins=80, color=BLUE)
    axes[0].xaxis.set_major_formatter(USD)
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].set_title(f"Price (skewness {df['price'].skew():.1f})")
    axes[1].hist(np.log(df["price"]), bins=80, color=GREEN)
    axes[1].set_title(f"log(price) (skewness {np.log(df['price']).skew():.1f})")
    for ax in axes:
        ax.set_ylabel("houses")
    save(fig, "01_price_distribution.png")


def fig_correlations(df):
    cols = [c for c in df.select_dtypes("number").columns
            if c not in ("id", "price") and not c.startswith("log_")]
    corr = df[cols].corrwith(np.log(df["price"]), method="spearman").sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(corr.index, corr.values, color=[RED if v < 0 else BLUE for v in corr])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Spearman correlation with log(price)")
    save(fig, "02_feature_correlations.png")


def fig_map(df):
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    d = df.sort_values("price")  # expensive houses drawn on top
    sc = ax.scatter(d["long"], d["lat"], c=np.log10(d["price"]), s=2, cmap="viridis",
                    vmin=np.log10(150_000), vmax=np.log10(2_000_000))
    ax.scatter(SPACE_NEEDLE[1], SPACE_NEEDLE[0], marker="*", s=320, color="red", edgecolor="black",
               label="Space Needle (downtown)")
    cb = fig.colorbar(sc, extend="both")
    ticks = [200_000, 300_000, 500_000, 1_000_000, 2_000_000]
    cb.set_ticks(np.log10(ticks), labels=["$200k", "$300k", "$500k", "$1M", "$2M"])
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title("Sale price by location")
    ax.legend(loc="lower left")
    save(fig, "03_price_map.png")


def fig_progress(abl):
    fig, ax1 = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(abl))
    bars = ax1.bar(x, abl["RMSE"], color=[GREY] + [BLUE] * (len(abl) - 1), width=0.6)
    ax1.bar_label(bars, labels=[f"${v / 1e3:,.0f}k" for v in abl["RMSE"]], padding=3)
    ax1.set_ylabel("test RMSE"); ax1.yaxis.set_major_formatter(USD)
    ax1.set_xticks(x, [s.split(". ", 1)[1] for s in abl["step"]], rotation=12)
    ax2 = ax1.twinx()
    ax2.plot(x, abl["R2"], color=RED, marker="o", lw=2)
    for xi, r in zip(x, abl["R2"]):
        ax2.annotate(f"R² {r:.2f}", (xi, r), textcoords="offset points", xytext=(0, 10), ha="center", color=RED,
                     fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("test R²", color=RED); ax2.grid(False)
    ax1.set_title("Project progress: what each step added (linear regression, test set)")
    save(fig, "04_project_progress.png")


def fig_model_ci(test_metrics, ci):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = list(test_metrics)
    for ax, metric in zip(axes, ["RMSE", "R2"]):
        vals = [test_metrics[n][metric] for n in names]
        c = ci[ci["metric"] == metric].set_index("model").loc[names]
        err = [np.array(vals) - c["ci_low"].values, c["ci_high"].values - np.array(vals)]
        ax.barh(names, vals, xerr=err, color=[MODEL_COLORS[n] for n in names], capsize=4)
        ax.invert_yaxis()
        ax.set_title(f"Test {metric} with 95% bootstrap CI")
        if metric == "RMSE":
            ax.xaxis.set_major_formatter(USD)
        else:
            ax.set_xlim(0, 1)
    save(fig, "05_model_comparison_ci.png")


def fig_regularization(searches):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (name, s) in zip(axes, searches.items()):
        a = s.cv_results_["param_regressor__model__alpha"].data.astype(float)
        m, sd = -s.cv_results_["mean_test_score"], s.cv_results_["std_test_score"]
        ax.plot(a, m, marker="o", ms=3, color=MODEL_COLORS[name])
        ax.fill_between(a, m - sd, m + sd, alpha=0.15, color=MODEL_COLORS[name])
        best = s.best_params_["regressor__model__alpha"]
        ax.axvline(best, color="black", ls="--", lw=1, label=f"best alpha = {best:.2g}")
        ax.set_xscale("log"); ax.yaxis.set_major_formatter(USD)
        ax.set_xlabel("alpha (penalty strength)"); ax.set_ylabel("5-fold CV RMSE")
        ax.set_title(f"{name}: validation curve"); ax.legend()
    save(fig, "06_regularization_curves.png")


def fig_effects(effects):
    e = effects.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = [GREY if p >= 0.05 else (BLUE if v > 0 else RED) for v, p in zip(e["effect_pct"], e["p_value"])]
    ax.errorbar(e["effect_pct"], e["feature"], xerr=[e["effect_pct"] - e["ci_low_pct"], e["ci_high_pct"] - e["effect_pct"]],
                fmt="none", ecolor="black", capsize=3, lw=1)
    ax.scatter(e["effect_pct"], e["feature"], color=colors, s=45, zorder=3)
    ax.axvline(0, color="black", lw=0.8)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_xlabel("% change in price per +1 standard deviation (95% CI)")
    ax.set_title("What drives price (OLS, zip-code fixed effects, robust SE)\ngrey = not significant at 5%")
    save(fig, "07_feature_effects_ci.png")


def fig_residuals(df):
    X = sm.add_constant((df[NUM_FEATURES] - df[NUM_FEATURES].mean()) / df[NUM_FEATURES].std())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (label, target) in zip(axes, [("price", df["price"]), ("log(price)", np.log(df["price"]))]):
        fit = sm.OLS(target.values, X).fit()
        ax.scatter(fit.fittedvalues, fit.resid, s=2, alpha=0.25, color=BLUE)
        ax.axhline(0, color=RED, lw=1)
        ax.set_xlabel(f"fitted {label}"); ax.set_ylabel("residual")
        ax.set_title(f"Residuals, target = {label}")
        if label == "price":
            ax.xaxis.set_major_formatter(USD); ax.yaxis.set_major_formatter(USD)
            ax.set_xlim(left=0)
    save(fig, "08_residual_diagnostics.png")


def fig_pred_vs_actual(y, pred, bounds80, name):
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.scatter(y, pred, s=3, alpha=0.3, color=BLUE)
    grid = np.logspace(np.log10(y.min()), np.log10(y.max()), 50)
    ax.plot(grid, grid, color=RED, lw=1.5, label="perfect prediction")
    ax.fill_between(grid, grid / bounds80[1], grid / bounds80[0], color=RED, alpha=0.12, label="80% prediction interval")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.xaxis.set_major_formatter(USD); ax.yaxis.set_major_formatter(USD)
    ax.set_xlabel("actual price"); ax.set_ylabel("predicted price")
    ax.set_title(f"{name}: predicted vs actual (test set)"); ax.legend()
    save(fig, "09_predicted_vs_actual.png")


def fig_segments(seg):
    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    fmt = lambda v: f"\\${v / 1e6:,.1f}M" if v >= 1e6 else f"\\${v / 1e3:,.0f}k"
    labels = [f"{r.segment}\n{fmt(r.pred_min)} - {fmt(r.pred_max)}" for r in seg.itertuples()]
    bars = ax1.bar(labels, seg["median_ape"], color=BLUE, width=0.6)
    ax1.bar_label(bars, labels=[f"{v:.1f}%" for v in seg["median_ape"]], padding=3)
    ax1.set_ylabel("median absolute % error"); ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_ylim(0, seg["median_ape"].max() * 1.35)
    ax2 = ax1.twinx()
    ax2.plot(labels, seg["coverage_80"] * 100, color=RED, marker="o", lw=2, label="80% interval coverage")
    ax2.axhline(80, color=RED, ls=":", lw=1)
    ax2.set_ylim(50, 100); ax2.yaxis.set_major_formatter(mtick.PercentFormatter()); ax2.grid(False)
    ax2.set_ylabel("interval coverage", color=RED); ax2.legend(loc="upper left")
    ax1.set_title("Error by predicted-price quintile (test set)")
    save(fig, "10_error_by_segment.png")


# ---------------------------------------------------------------- pipeline
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df, removed = load_dataset()
    train, test = split(df)
    print(f"{len(df):,} rows after removing {removed}; train {len(train):,} / test {len(test):,}")

    abl = ablation(train, test)
    models, searches = fit_models(train)

    test_preds = {n: m.predict(model_inputs(n, test)) for n, m in models.items()}
    test_metrics = {n: metrics(test["price"], p) for n, p in test_preds.items()}
    train_metrics = {n: metrics(train["price"], m.predict(model_inputs(n, train))) for n, m in models.items()}

    full = ["Linear", "Ridge", "Lasso"]
    # same folds everywhere, so the grid search scores can be reused for Ridge/Lasso
    s = -cross_val_score(models["Linear"], model_inputs("Linear", train), train["price"], cv=cv_splitter(),
                         scoring="neg_root_mean_squared_error", n_jobs=-1)
    cv_rmse = {"Linear": {"mean": float(s.mean()), "std": float(s.std())}}
    for n, search in searches.items():
        i = search.best_index_
        cv_rmse[n] = {"mean": float(-search.cv_results_["mean_test_score"][i]),
                      "std": float(search.cv_results_["std_test_score"][i])}
    chosen = min(full, key=lambda n: cv_rmse[n]["mean"])  # chosen on CV, never on the test set

    ci, diffs = bootstrap(test["price"], test_preds, n_boot=1000,
                          pairs=[("Ridge", "Linear"), ("Lasso", "Linear"), ("Ridge", "Lasso"),
                                 (chosen, "Baseline (sqft_living)")])

    oof = cross_val_predict(models[chosen], model_inputs(chosen, train), train["price"], cv=cv_splitter(), n_jobs=-1)
    bounds = interval_bounds(np.log(train["price"].values) - np.log(oof))
    coverage = interval_coverage(test["price"], test_preds[chosen], bounds)
    seg = error_by_segment(test["price"], test_preds[chosen], bounds[0.8])

    vif = vif_table(train, NUM_FEATURES)
    het = heteroscedasticity(train, NUM_FEATURES)
    effects, ols_fit = coefficient_inference(train, NUM_FEATURES)
    lasso_zero = int((np.abs(models["Lasso"].regressor_.named_steps["model"].coef_) < 1e-10).sum())
    n_coef = int(models["Lasso"].regressor_.named_steps["model"].coef_.size)

    zip_fx = ols_fit.params[[c for c in ols_fit.params.index if c.startswith("zip_")]]
    zip_fx = (np.exp(zip_fx) - 1) * 100

    fig_price_distribution(df); fig_correlations(df); fig_map(df); fig_progress(abl)
    fig_model_ci(test_metrics, ci); fig_regularization(searches); fig_effects(effects)
    fig_residuals(train); fig_pred_vs_actual(test["price"].values, test_preds[chosen], bounds[0.8], chosen)
    fig_segments(seg)

    results = {
        "data": {"rows_raw": len(df) + removed, "rows_removed": removed, "rows": len(df),
                 "train": len(train), "test": len(test), "price_median": float(df["price"].median()),
                 "price_skew": float(df["price"].skew()), "log_price_skew": float(np.log(df["price"]).skew()),
                 "n_zipcodes": int(df["zipcode"].nunique())},
        "ablation": abl.to_dict(orient="records"),
        "test_metrics": test_metrics, "train_metrics": train_metrics,
        "bootstrap_ci": ci.to_dict(orient="records"), "bootstrap_diffs": diffs.to_dict(orient="records"),
        "cv_rmse": cv_rmse, "chosen_model": chosen,
        "best_alpha": {n: float(s.best_params_["regressor__model__alpha"]) for n, s in searches.items()},
        "lasso_zero_coefs": lasso_zero, "n_coefs": n_coef,
        "vif": vif.to_dict(orient="records"), "heteroscedasticity": het,
        "effects": effects.to_dict(orient="records"),
        "zip_effects": {"top": zip_fx.sort_values(ascending=False).head(3).round(1).to_dict(),
                        "bottom": zip_fx.sort_values().head(3).round(1).to_dict()},
        "prediction_interval": {str(k): {"low_mult": v[0], "high_mult": v[1], "test_coverage": coverage[k]}
                                for k, v in bounds.items()},
        "error_by_segment": seg.astype({"segment": str}).to_dict(orient="records"),
    }
    out = ROOT / "outputs" / "metrics.json"
    out.write_text(json.dumps(results, indent=2, default=float))
    print("wrote", out)
    update_readme(results)
    return results


if __name__ == "__main__":
    main()
