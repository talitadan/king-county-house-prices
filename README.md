# King County House Prices: Regression with Statistical Validation

[![tests](https://github.com/talitadan/king-county-house-prices/actions/workflows/tests.yml/badge.svg)](https://github.com/talitadan/king-county-house-prices/actions/workflows/tests.yml)

> Predicting house sale prices in King County, WA with Linear, Ridge and Lasso regression, and checking every result statistically: bootstrap confidence intervals, paired model comparisons, multicollinearity and heteroscedasticity tests, robust coefficient inference and prediction intervals validated on held-out data.

## Problem

Pricing a house is one of the biggest financial decisions most people make, and the first number on the table (a listing price, an offer, an appraisal) anchors everything after it. A model that predicts price from the characteristics of the house can give that first estimate quickly, but only if we know **how wrong it can be** and **where it should not be trusted**.

This project started as a course assignment (compare Linear, Ridge and Lasso using R², MAE and RMSE). I extended it to answer the questions that matter before anyone uses the numbers: is the improvement real or noise, which features actually drive price, and how big is the uncertainty for a given house.

## Why These Analyses Matter

A single R² on one test split says how good the model looked once. It doesn't say whether it would hold up, so each analysis here answers a specific risk:

| Analysis | Risk it protects against |
|---|---|
| Step-by-step ablation | Not knowing which part of the work created the value, and spending effort in the wrong place |
| Bootstrap confidence intervals | Treating a lucky test split as a real improvement |
| Paired bootstrap between models | Picking a "better" model whose advantage is just noise |
| Train vs test and cross-validation | Overfitting: a model that memorizes instead of generalizing |
| VIF (multicollinearity) | Explaining price with coefficients that are unstable and misleading |
| Breusch-Pagan (heteroscedasticity) | Confidence intervals that are too narrow, so effects look more certain than they are |
| Prediction intervals with measured coverage | Giving one number as if it were exact, when the honest answer is a range |
| Error by price segment | Using the model where it is weakest without knowing it |

## Data Source

[House Sales in King County, USA](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction) (Kaggle, CC0 public domain): 21,613 sales between May 2014 and May 2015 in King County, WA, which includes Seattle. The csv is included in `data/`.

| Column(s) | Meaning |
|---|---|
| `price` | Sale price (target) |
| `sqft_living`, `sqft_lot`, `sqft_above`, `sqft_basement` | Interior, lot, above-ground and basement area |
| `bedrooms`, `bathrooms`, `floors` | Layout |
| `grade`, `condition`, `view`, `waterfront` | Construction quality (1-13), condition (1-5), view (0-4), waterfront flag |
| `yr_built`, `yr_renovated` | Construction and renovation year |
| `zipcode`, `lat`, `long` | Location |
| `sqft_living15`, `sqft_lot15` | Average size of the 15 nearest houses |

## Analysis Plan

| Element | Choice | Why |
|---|---|---|
| Split | 75% train / 25% test, fixed seed | Test set used only for the final evaluation |
| Target | log(price), predictions converted back to dollars | Price is very skewed; errors become proportional to the price |
| Metrics | R², MAE, RMSE (in dollars) and median % error | R² for fit, MAE for the typical error, RMSE to penalize large misses |
| Model selection | 5-fold CV on train for alpha and for choosing the final model | Never tune or choose on the test set |
| Uncertainty | 1,000 paired bootstrap resamples of the test set | Intervals for every metric and for differences between models |
| Inference | OLS with zip-code fixed effects and HC3 robust errors | Readable effects with honest confidence intervals |

## Approach

1. **Cleaning** (`src/data.py`): parse dates and remove 17 impossible rows (33 bedrooms in 1,620 sqft, 0 bedrooms or 0 bathrooms).
2. **Feature engineering** (`src/data.py`): distance to the Space Needle (haversine), house age at sale, renovation flag and years since last update, basement flag, log of the size columns, zip code as dummies.
3. **Models** (`src/modeling.py`): one sklearn pipeline (scaling + one-hot + regressor on log price) for Linear, Ridge and Lasso, with alpha tuned by 5-fold cross-validation; plus an ablation that adds one block of features at a time.
4. **Statistics** (`src/statistics_eval.py`): bootstrap CIs, paired comparisons, VIF, Breusch-Pagan, robust OLS inference, empirical prediction intervals and error by segment.
5. **Report** (`src/run_analysis.py`, `src/readme.py`): exports the figures and `outputs/metrics.json`, and rewrites the results sections of this README from the computed numbers.
6. **Notebook** (`notebooks/`): the exploratory version of the project, step by step.

## Tech Stack

Python, pandas, NumPy, scikit-learn, statsmodels, SciPy, matplotlib, Jupyter, pytest, GitHub Actions

<!-- RESULTS:START -->

## Project Progress in Numbers

Each row adds one block of work to a plain linear regression and measures it on the same held-out test set (5,399 sales). This is the clearest way I found to show what actually moved the needle.

| Step | Features | Test R² | Test RMSE | Test MAE | Median % error |
|---|---|---|---|---|---|
| 1. sqft_living only | 1 | 0.499 | $262,880 | $172,516 | 27.8% |
| 2. + log(price) target | 1 | 0.422 | $282,264 | $168,423 | 26.6% |
| 3. + house characteristics | 9 | 0.636 | $224,040 | $140,883 | 22.7% |
| 4. + engineered features | 18 | 0.808 | $162,811 | $96,216 | 14.1% |
| 5. + zip code | 19 | 0.887 | $124,843 | $72,677 | 9.8% |

![Project progress](outputs/figures/04_project_progress.png)

- **Location work was the biggest single gain.** Engineered features (distance to downtown, age, renovation, neighbourhood size) cut RMSE from $224k to $163k, and zip codes took it to $125k. Together that is 44% less error than the house characteristics alone.
- **The log target only pays off with enough features.** On its own (step 2) it made the dollar error worse ($263k → $282k), because a single size variable cannot explain the expensive tail in percentage terms. Once location is in the model, predicting log(price) keeps errors proportional to the price of the house (see residual diagnostics below).
- **Overall:** from the first model in class to the final one, test R² went from 0.50 to 0.89, RMSE from $263k to $125k (-53%) and the median error from 28% to 10% of the sale price.

## Key Findings (EDA)

![Price distribution](outputs/figures/01_price_distribution.png)

- **Prices are heavily right-skewed** (skewness 4.0, median $450,000). On the log scale the skewness drops to 0.4, which is why the models predict log(price).
- **17 rows removed** out of 21,613: a 33-bedroom house with 1,620 sqft (almost certainly a typo) and houses with 0 bedrooms or 0 bathrooms.

![Price map](outputs/figures/03_price_map.png)

- **Location is visible at a glance**: the expensive homes sit around downtown Seattle, Bellevue/Medina and the waterfront, and prices fall towards the south of the county. This motivated the distance and zip-code features.

![Correlations](outputs/figures/02_feature_correlations.png)

## Model Results

Trained on 16,197 sales, evaluated on 5,399 held-out sales. Intervals are 95% bootstrap confidence intervals (1,000 resamples of the test set).

| Model | Test R² | Test MAE | Test RMSE (95% CI) | 5-fold CV RMSE | Train → test gap |
|---|---|---|---|---|---|
| Baseline (sqft_living) | 0.499 | $172,516 | $262,880 ($242k - $286k) | - | - |
| Linear | 0.887 | $72,677 | $124,843 ($117k - $133k) | $127,266 ± $5,873 | -1.5% |
| **Ridge** | 0.887 | $72,677 | $124,858 ($117k - $133k) | $127,258 ± $5,845 | -1.5% |
| Lasso | 0.887 | $72,672 | $124,686 ($116k - $133k) | $127,262 ± $5,904 | -1.6% |

![Model comparison](outputs/figures/05_model_comparison_ci.png)

Best alphas chosen by cross-validation: Ridge = 0.0011, Lasso = 5.6e-06. Both are tiny, so the penalized models end up very close to ordinary least squares, and Lasso kept 85 of 87 coefficients.

![Regularization curves](outputs/figures/06_regularization_curves.png)

The model used from here on is **Ridge**, picked by the lowest cross-validated RMSE on the training data (not by the test set, to avoid choosing the model that got lucky on the test split).

## Statistical Rigor

| Question | Result |
|---|---|
| Is the final model really better than the baseline? | RMSE difference -$138,137 (95% CI -$158,848 to -$120,733), bootstrap p < 0.001 |
| Ridge vs Linear (paired bootstrap) | $16 RMSE (95% CI -$10 to $45), p = 0.26 |
| Lasso vs Linear (paired bootstrap) | -$159 RMSE (95% CI -$325 to -$37), p = 0.004 |
| Overfitting: train vs test RMSE | test RMSE within 1.6% of train for all three models |
| Multicollinearity (VIF) | years_since_update and house_age: VIF ≈ 38; next highest log_sqft_lot 7.0 |
| Heteroscedasticity (Breusch-Pagan LM) | price target: 1,179; log(price) target: 889 (both p < 0.001) |
| 80% prediction interval, test coverage | 79.0% (interval = prediction × 0.81 to × 1.22) |
| 95% prediction interval, test coverage | 94.5% (interval = prediction × 0.69 to × 1.42) |

What these numbers say:

- **The improvement over the baseline is real, not noise**: the confidence interval of the RMSE difference is far from zero.
- **Statistical vs practical significance.** Ridge and Linear are indistinguishable. Lasso is "significantly" better than Linear, but by only $159 of RMSE (0.13%), which no one would notice in practice. With 5,000+ test houses even tiny differences become significant, so I report the size of the effect, not only the p-value.
- **Regularization was not needed here.** There is no overfitting gap and ~16k rows for ~90 coefficients, so Ridge and Lasso have nothing to fix. They would matter more with fewer rows or many more features.
- **Multicollinearity explains odd coefficients.** `house_age` and `years_since_update` are almost the same variable for houses never renovated (VIF ≈ 38), so their individual coefficients should not be interpreted on their own. Predictions are unaffected.
- **The log target reduces, but does not remove, heteroscedasticity** (LM statistic 1,179 → 889). That is why the coefficient confidence intervals below use heteroscedasticity-robust (HC3) standard errors.

![Residual diagnostics](outputs/figures/08_residual_diagnostics.png)

### What drives price

OLS on log(price) with standardized features, zip-code fixed effects and HC3 robust standard errors. Each value is the % change in price for a one-standard-deviation increase, holding everything else fixed.

![Feature effects](outputs/figures/07_feature_effects_ci.png)

- **Distance from downtown**: -20.5% (95% CI -22.2% to -18.7%), even after controlling for zip code.
- **Living area**: +18.7% and **grade** (construction quality): +11.9%.
- **Zip code**: 98039 is +113% and 98004 +80% versus the reference zip (98001), while 98168 is -22%. The same house can be worth roughly twice as much depending on the neighbourhood.
- **Bedrooms** is slightly negative (-1.3%): for the same square footage, more bedrooms means smaller rooms.
- Not significant at 5%: `years_since_update`, `lat`, `renovated`. `lat` adds nothing once distance and zip code are known.

## Where the Model Can Be Trusted

The prediction intervals come from out-of-fold residuals on the training set and were then checked on the test set: the 80% interval contains the real price for 79.0% of test houses, so the stated uncertainty is honest. For a house predicted at $500,000, the 80% range is **$405,766 to $610,538**.

![Predicted vs actual](outputs/figures/09_predicted_vs_actual.png)

| Predicted price segment | Houses | MAE | Median % error | 80% interval coverage |
|---|---|---|---|---|
| Q1: $111k - $298k | 1,080 | $34,535 | 10.0% | 76.2% |
| Q2: $298k - $399k | 1,080 | $43,377 | 9.6% | 82.0% |
| Q3: $399k - $512k | 1,079 | $57,980 | 9.6% | 80.9% |
| Q4: $512k - $689k | 1,080 | $73,368 | 9.2% | 80.9% |
| Q5: $689k - $5.9M | 1,080 | $154,111 | 10.8% | 75.0% |

![Error by segment](outputs/figures/10_error_by_segment.png)

- In the middle of the market ($298k - $689k) the median error is 9.2-9.6% and the intervals are well calibrated.
- At both ends coverage drops to 76% (cheapest) and 75% (most expensive), and the top segment has an average error of $154,111. Very cheap and luxury homes probably depend more on things this dataset doesn't record (interior finish, exact view, state of repair), so their estimates need more caution.

## Business Recommendation

**Decision framed:** can this model be used to give a first price estimate for a house in King County, and how far can it be trusted?

1. **Yes, as a first estimate with a range, not a single number.** A typical house is predicted within ~10%, and the 80% range (about -19% / +22%) is reliable on unseen data. Showing the range avoids false precision.
2. **Automate the middle, review the edges.** For predictions between $298k and $689k the model is consistent. Above $689k a human appraisal should confirm the number.
3. **Invest in location data before more complex models.** Location features explained more than any change of algorithm: Ridge and Lasso changed RMSE by less than 0.2%, while location cut it by 44%.
4. **Retrain before real use.** The data covers 2014-2015 sales; the relationships are useful, but the dollar values are out of date.

<!-- RESULTS:END -->

## Architecture

```
data/
  kc_house_data.csv          <- raw Kaggle data
notebooks/
  Housing_Prices_King_County.ipynb  <- exploratory notebook
src/
  data.py                    <- loading, cleaning, feature engineering
  modeling.py                <- pipelines, CV tuning, ablation
  statistics_eval.py         <- bootstrap, VIF, Breusch-Pagan, robust OLS, prediction intervals
  run_analysis.py            <- runs everything, exports figures and metrics
  readme.py                  <- writes the results sections of this README
outputs/
  figures/                   <- exported charts
  metrics.json               <- every computed number
tests/                       <- unit tests on synthetic data
```

## Setup

1. `pip install -r requirements.txt`
2. `python src/run_analysis.py` (about 7 minutes, most of it is the Lasso grid search)
3. Optionally open `notebooks/Housing_Prices_King_County.ipynb`

Run the tests with `pip install pytest && pytest`. They use synthetic data, so they run in seconds.

## What I'd Improve Next

1. **Retrain on recent sales.** The data covers 2014-2015, so the relationships (location, size, quality) are still useful but the dollar values are out of date.
2. **Try gradient boosting (LightGBM/XGBoost).** Linear models miss interactions, for example a view is probably worth more on a waterfront house. I'd compare it using the same bootstrap framework, to check if any gain is real and not just noise.
3. **Split by house, not by sale.** 177 houses were sold more than once in the period, so the same house can appear in train and test. A group-aware split by `id` would make the test set fully independent.
4. **Validate on unseen neighbourhoods.** Leaving whole zip codes out of training would show how the model behaves in an area it has never seen.
