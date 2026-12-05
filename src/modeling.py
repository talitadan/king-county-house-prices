"""Model pipelines, hyperparameter search and the step-by-step feature ablation."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CAT_FEATURES, ENGINEERED_FEATURES, HOUSE_FEATURES, NUM_FEATURES, SIZE_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.25
RIDGE_ALPHAS = np.logspace(-4, 3.5, 30)
LASSO_ALPHAS = np.logspace(-6, -1, 21)  # below 1e-6 Lasso is plain OLS and very slow to converge


def split(df):
    return train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def make_model(estimator, num=NUM_FEATURES, cat=CAT_FEATURES, log_target=True):
    """Scaler (+ one-hot zip codes) + estimator, optionally trained on log(price)."""
    steps = [("num", StandardScaler(), list(num))]
    if cat:
        steps.append(("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), list(cat)))
    pipe = Pipeline([("prep", ColumnTransformer(steps)), ("model", estimator)])
    if not log_target:
        return pipe
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MedAPE": float(np.median(np.abs(y_true - y_pred) / y_true) * 100),
    }


def cv_splitter():
    return KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def fit_models(train, ridge_alphas=RIDGE_ALPHAS, lasso_alphas=LASSO_ALPHAS):
    """Fit the baseline and the three full models. Alphas are chosen by 5-fold CV on train only."""
    X, y = train, train["price"]
    features = NUM_FEATURES + CAT_FEATURES
    models = {
        "Baseline (sqft_living)": make_model(LinearRegression(), ["sqft_living"], [], log_target=False)
        .fit(X[["sqft_living"]], y),
        "Linear": make_model(LinearRegression()).fit(X[features], y),
    }
    searches = {}
    for name, est, grid in [("Ridge", Ridge(), ridge_alphas),
                            ("Lasso", Lasso(max_iter=50_000), lasso_alphas)]:
        search = GridSearchCV(make_model(est), {"regressor__model__alpha": grid}, cv=cv_splitter(),
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
        searches[name] = search.fit(X[features], y)
        models[name] = search.best_estimator_
    return models, searches


def model_inputs(name, df):
    return df[["sqft_living"]] if name.startswith("Baseline") else df[NUM_FEATURES + CAT_FEATURES]


def ablation(train, test):
    """Add one block of work at a time and measure the test-set effect (plain linear regression)."""
    steps = [
        ("1. sqft_living only", dict(num=["sqft_living"], cat=[], log_target=False)),
        ("2. + log(price) target", dict(num=SIZE_FEATURES, cat=[], log_target=True)),
        ("3. + house characteristics", dict(num=SIZE_FEATURES + HOUSE_FEATURES, cat=[])),
        ("4. + engineered features", dict(num=NUM_FEATURES, cat=[])),
        ("5. + zip code", dict(num=NUM_FEATURES, cat=CAT_FEATURES)),
    ]
    rows = []
    for label, cfg in steps:
        cols = list(cfg["num"]) + list(cfg["cat"])
        model = make_model(LinearRegression(), **cfg).fit(train[cols], train["price"])
        rows.append({"step": label, "n_features": len(cols), **metrics(test["price"], model.predict(test[cols]))})
    return pd.DataFrame(rows)
