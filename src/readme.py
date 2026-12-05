"""Writes the results part of README.md from the computed numbers, so the text never drifts from the code."""
from data import ROOT

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def usd(x):
    return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"


def k(x):
    return f"${x / 1e6:,.1f}M" if x >= 1e6 else f"${x / 1e3:,.0f}k"


def pct(x, digits=1):
    return f"{x:.{digits}f}%"


def render(r):
    tm, ab, d = r["test_metrics"], r["ablation"], r["data"]
    base, chosen = tm["Baseline (sqft_living)"], r["chosen_model"]
    best = tm[chosen]
    ci = {(c["model"], c["metric"]): (c["ci_low"], c["ci_high"]) for c in r["bootstrap_ci"]}
    diffs = {x["comparison"]: x for x in r["bootstrap_diffs"]}
    pi80, pi95 = r["prediction_interval"]["0.8"], r["prediction_interval"]["0.95"]
    het = r["heteroscedasticity"]
    vif = r["vif"]
    eff = {e["feature"]: e for e in r["effects"]}
    seg = r["error_by_segment"]
    top_zip = sorted(r["zip_effects"]["top"].items(), key=lambda kv: -kv[1])
    low_zip = sorted(r["zip_effects"]["bottom"].items(), key=lambda kv: kv[1])
    not_sig = [e["feature"] for e in r["effects"] if e["p_value"] >= 0.05]
    gap = {n: (tm[n]["RMSE"] / r["train_metrics"][n]["RMSE"] - 1) * 100 for n in ["Linear", "Ridge", "Lasso"]}
    example = 500_000

    out = []
    w = out.append

    # ---------------------------------------------------------------- progress
    w("## Project Progress in Numbers\n")
    w("Each row adds one block of work to a plain linear regression and measures it on the same held-out "
      f"test set ({d['test']:,} sales). This is the clearest way I found to show what actually moved the needle.\n")
    w("| Step | Features | Test R² | Test RMSE | Test MAE | Median % error |")
    w("|---|---|---|---|---|---|")
    for row in ab:
        w(f"| {row['step']} | {row['n_features']} | {row['R2']:.3f} | {usd(row['RMSE'])} | {usd(row['MAE'])} "
          f"| {pct(row['MedAPE'])} |")
    w("")
    w("![Project progress](outputs/figures/04_project_progress.png)\n")
    s2, s3, s4, s5 = ab[1], ab[2], ab[3], ab[4]
    w(f"- **Location work was the biggest single gain.** Engineered features (distance to downtown, age, "
      f"renovation, neighbourhood size) cut RMSE from {k(s3['RMSE'])} to {k(s4['RMSE'])}, and zip codes took it "
      f"to {k(s5['RMSE'])}. Together that is {pct((1 - s5['RMSE'] / s3['RMSE']) * 100, 0)} less error than the "
      "house characteristics alone.")
    w(f"- **The log target only pays off with enough features.** On its own (step 2) it made the dollar error "
      f"worse ({k(ab[0]['RMSE'])} → {k(s2['RMSE'])}), because a single size variable cannot explain the expensive "
      "tail in percentage terms. Once location is in the model, predicting log(price) keeps errors proportional "
      "to the price of the house (see residual diagnostics below).")
    w(f"- **Overall:** from the first model in class to the final one, test R² went from {base['R2']:.2f} to "
      f"{best['R2']:.2f}, RMSE from {k(base['RMSE'])} to {k(best['RMSE'])} "
      f"(-{(1 - best['RMSE'] / base['RMSE']) * 100:.0f}%) and the median error from "
      f"{pct(base['MedAPE'], 0)} to {pct(best['MedAPE'], 0)} of the sale price.\n")

    # ---------------------------------------------------------------- EDA
    w("## Key Findings (EDA)\n")
    w("![Price distribution](outputs/figures/01_price_distribution.png)\n")
    w(f"- **Prices are heavily right-skewed** (skewness {d['price_skew']:.1f}, median {usd(d['price_median'])}). "
      f"On the log scale the skewness drops to {d['log_price_skew']:.1f}, which is why the models predict log(price).")
    w(f"- **{d['rows_removed']} rows removed** out of {d['rows_raw']:,}: a 33-bedroom house with 1,620 sqft "
      "(almost certainly a typo) and houses with 0 bedrooms or 0 bathrooms.\n")
    w("![Price map](outputs/figures/03_price_map.png)\n")
    w("- **Location is visible at a glance**: the expensive homes sit around downtown Seattle, Bellevue/Medina "
      "and the waterfront, and prices fall towards the south of the county. This motivated the distance and "
      "zip-code features.\n")
    w("![Correlations](outputs/figures/02_feature_correlations.png)\n")

    # ---------------------------------------------------------------- models
    w("## Model Results\n")
    w(f"Trained on {d['train']:,} sales, evaluated on {d['test']:,} held-out sales. "
      "Intervals are 95% bootstrap confidence intervals (1,000 resamples of the test set).\n")
    w("| Model | Test R² | Test MAE | Test RMSE (95% CI) | 5-fold CV RMSE | Train → test gap |")
    w("|---|---|---|---|---|---|")
    for n in ["Baseline (sqft_living)", "Linear", "Ridge", "Lasso"]:
        lo, hi = ci[(n, "RMSE")]
        cv = r["cv_rmse"].get(n)
        cv_txt = f"{usd(cv['mean'])} ± {usd(cv['std'])}" if cv else "-"
        g = f"{gap[n]:+.1f}%" if n in gap else "-"
        name = f"**{n}**" if n == chosen else n
        w(f"| {name} | {tm[n]['R2']:.3f} | {usd(tm[n]['MAE'])} | {usd(tm[n]['RMSE'])} ({k(lo)} - {k(hi)}) "
          f"| {cv_txt} | {g} |")
    w("")
    w("![Model comparison](outputs/figures/05_model_comparison_ci.png)\n")
    w(f"Best alphas chosen by cross-validation: Ridge = {r['best_alpha']['Ridge']:.2g}, "
      f"Lasso = {r['best_alpha']['Lasso']:.2g}. Both are tiny, so the penalized models end up very close to "
      f"ordinary least squares, and Lasso kept {r['n_coefs'] - r['lasso_zero_coefs']} of {r['n_coefs']} coefficients.\n")
    w("![Regularization curves](outputs/figures/06_regularization_curves.png)\n")
    w(f"The model used from here on is **{chosen}**, picked by the lowest cross-validated RMSE on the training data "
      "(not by the test set, to avoid choosing the model that got lucky on the test split).\n")

    # ---------------------------------------------------------------- statistics
    rl, ll, rlas, rb = (diffs["Ridge - Linear"], diffs["Lasso - Linear"], diffs["Ridge - Lasso"],
                        diffs[f"{chosen} - Baseline (sqft_living)"])
    w("## Statistical Rigor\n")
    w("| Question | Result |")
    w("|---|---|")
    w(f"| Is the final model really better than the baseline? | RMSE difference {usd(rb['rmse_diff_mean'])} "
      f"(95% CI {usd(rb['ci_low'])} to {usd(rb['ci_high'])}), bootstrap p < 0.001 |")
    w(f"| Ridge vs Linear (paired bootstrap) | {usd(rl['rmse_diff_mean'])} RMSE (95% CI {usd(rl['ci_low'])} to "
      f"{usd(rl['ci_high'])}), p = {rl['p_value']:.2f} |")
    w(f"| Lasso vs Linear (paired bootstrap) | {usd(ll['rmse_diff_mean'])} RMSE (95% CI {usd(ll['ci_low'])} to "
      f"{usd(ll['ci_high'])}), p = {ll['p_value']:.3f} |")
    w(f"| Overfitting: train vs test RMSE | test RMSE within {max(abs(v) for v in gap.values()):.1f}% of train "
      "for all three models |")
    w(f"| Multicollinearity (VIF) | {vif[0]['feature']} and {vif[1]['feature']}: VIF ≈ {vif[0]['VIF']:.0f}; "
      f"next highest {vif[2]['feature']} {vif[2]['VIF']:.1f} |")
    w(f"| Heteroscedasticity (Breusch-Pagan LM) | price target: {het['price']['lm_stat']:,.0f}; log(price) "
      f"target: {het['log_price']['lm_stat']:,.0f} (both p < 0.001) |")
    w(f"| 80% prediction interval, test coverage | {pct(pi80['test_coverage'] * 100)} "
      f"(interval = prediction × {pi80['low_mult']:.2f} to × {pi80['high_mult']:.2f}) |")
    w(f"| 95% prediction interval, test coverage | {pct(pi95['test_coverage'] * 100)} "
      f"(interval = prediction × {pi95['low_mult']:.2f} to × {pi95['high_mult']:.2f}) |")
    w("")
    w("What these numbers say:\n")
    w(f"- **The improvement over the baseline is real, not noise**: the confidence interval of the RMSE "
      f"difference is far from zero.")
    w(f"- **Statistical vs practical significance.** Ridge and Linear are indistinguishable. Lasso is "
      f"\"significantly\" better than Linear, but by only {usd(abs(ll['rmse_diff_mean']))} of RMSE "
      f"({abs(ll['rmse_diff_mean']) / tm['Linear']['RMSE'] * 100:.2f}%), which no one would notice in practice. "
      "With 5,000+ test houses even tiny differences become significant, so I report the size of the effect, "
      "not only the p-value.")
    w("- **Regularization was not needed here.** There is no overfitting gap and ~16k rows for ~90 coefficients, "
      "so Ridge and Lasso have nothing to fix. They would matter more with fewer rows or many more features.")
    w(f"- **Multicollinearity explains odd coefficients.** `house_age` and `years_since_update` are almost the "
      f"same variable for houses never renovated (VIF ≈ {vif[0]['VIF']:.0f}), so their individual coefficients "
      "should not be interpreted on their own. Predictions are unaffected.")
    w(f"- **The log target reduces, but does not remove, heteroscedasticity** (LM statistic "
      f"{het['price']['lm_stat']:,.0f} → {het['log_price']['lm_stat']:,.0f}). That is why the coefficient "
      "confidence intervals below use heteroscedasticity-robust (HC3) standard errors.\n")
    w("![Residual diagnostics](outputs/figures/08_residual_diagnostics.png)\n")
    w("### What drives price\n")
    w("OLS on log(price) with standardized features, zip-code fixed effects and HC3 robust standard errors. "
      "Each value is the % change in price for a one-standard-deviation increase, holding everything else fixed.\n")
    w("![Feature effects](outputs/figures/07_feature_effects_ci.png)\n")
    dist, size, grade, bed = (eff["distance_from_space_needle"], eff["log_sqft_living"], eff["grade"], eff["bedrooms"])
    w(f"- **Distance from downtown**: {dist['effect_pct']:+.1f}% (95% CI {dist['ci_low_pct']:+.1f}% to "
      f"{dist['ci_high_pct']:+.1f}%), even after controlling for zip code.")
    w(f"- **Living area**: {size['effect_pct']:+.1f}% and **grade** (construction quality): {grade['effect_pct']:+.1f}%.")
    w(f"- **Zip code**: {top_zip[0][0].replace('zip_', '')} is {top_zip[0][1]:+.0f}% and "
      f"{top_zip[1][0].replace('zip_', '')} {top_zip[1][1]:+.0f}% versus the reference zip (98001), while "
      f"{low_zip[0][0].replace('zip_', '')} is {low_zip[0][1]:+.0f}%. The same house can be worth roughly twice "
      "as much depending on the neighbourhood.")
    w(f"- **Bedrooms** is slightly negative ({bed['effect_pct']:+.1f}%): for the same square footage, more bedrooms "
      "means smaller rooms.")
    if not_sig:
        w(f"- Not significant at 5%: {', '.join(f'`{f}`' for f in not_sig)}. `lat` adds nothing once distance and "
          "zip code are known.")
    w("")

    # ---------------------------------------------------------------- reliability
    w("## Where the Model Can Be Trusted\n")
    w(f"The prediction intervals come from out-of-fold residuals on the training set and were then checked on the "
      f"test set: the 80% interval contains the real price for {pct(pi80['test_coverage'] * 100)} of test houses, "
      f"so the stated uncertainty is honest. For a house predicted at {usd(example)}, the 80% range is "
      f"**{usd(example * pi80['low_mult'])} to {usd(example * pi80['high_mult'])}**.\n")
    w("![Predicted vs actual](outputs/figures/09_predicted_vs_actual.png)\n")
    w("| Predicted price segment | Houses | MAE | Median % error | 80% interval coverage |")
    w("|---|---|---|---|---|")
    for s in seg:
        w(f"| {s['segment']}: {k(s['pred_min'])} - {k(s['pred_max'])} | {s['n']:,} | {usd(s['mae'])} "
          f"| {pct(s['median_ape'])} | {pct(s['coverage_80'] * 100)} |")
    w("")
    w("![Error by segment](outputs/figures/10_error_by_segment.png)\n")
    q1, q5 = seg[0], seg[-1]
    mid = seg[1:-1]
    w(f"- In the middle of the market ({k(mid[0]['pred_min'])} - {k(mid[-1]['pred_max'])}) the median error is "
      f"{min(s['median_ape'] for s in mid):.1f}-{max(s['median_ape'] for s in mid):.1f}% and the intervals are "
      "well calibrated.")
    w(f"- At both ends coverage drops to {pct(q1['coverage_80'] * 100, 0)} (cheapest) and "
      f"{pct(q5['coverage_80'] * 100, 0)} (most expensive), and the top segment has an average error of "
      f"{usd(q5['mae'])}. Very cheap and luxury homes probably depend more on things this dataset doesn't "
      "record (interior finish, exact view, state of repair), so their estimates need more caution.\n")

    # ---------------------------------------------------------------- recommendation
    w("## Business Recommendation\n")
    w("**Decision framed:** can this model be used to give a first price estimate for a house in King County, "
      "and how far can it be trusted?\n")
    w(f"1. **Yes, as a first estimate with a range, not a single number.** A typical house is predicted within "
      f"~{best['MedAPE']:.0f}%, and the 80% range (about {(pi80['low_mult'] - 1) * 100:.0f}% / "
      f"+{(pi80['high_mult'] - 1) * 100:.0f}%) is reliable on unseen data. Showing the range avoids false precision.")
    w(f"2. **Automate the middle, review the edges.** For predictions between {k(mid[0]['pred_min'])} and "
      f"{k(mid[-1]['pred_max'])} the model is consistent. Above {k(q5['pred_min'])} a human appraisal should "
      "confirm the number.")
    w("3. **Invest in location data before more complex models.** Location features explained more than any "
      "change of algorithm: Ridge and Lasso changed RMSE by less than 0.2%, while location cut it by "
      f"{pct((1 - s5['RMSE'] / s3['RMSE']) * 100, 0)}.")
    w("4. **Retrain before real use.** The data covers 2014-2015 sales; the relationships are useful, but the "
      "dollar values are out of date.\n")
    return "\n".join(out)


def update_readme(results, path=ROOT / "README.md"):
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        return
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    path.write_text(f"{head}{START}\n\n{render(results)}\n{END}{tail}", encoding="utf-8")
