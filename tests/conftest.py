import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def raw_df():
    """Synthetic data with the same columns as kc_house_data.csv and a known price structure."""
    rng = np.random.default_rng(0)
    n = 1500
    zips = [str(98001 + i) for i in range(10)]
    zip_effect = dict(zip(zips, rng.normal(0, 0.3, len(zips))))
    zipcode = rng.choice(zips, n)
    sqft = rng.lognormal(7.5, 0.35, n).round()
    grade = rng.integers(5, 12, n)
    yr_built = rng.integers(1920, 2014, n)
    log_price = 5.0 + 0.9 * np.log(sqft) + 0.12 * grade + pd.Series(zipcode).map(zip_effect).values \
        + rng.normal(0, 0.15, n)
    df = pd.DataFrame({
        "id": np.arange(n),
        "date": rng.choice(["20141013T000000", "20150225T000000"], n),
        "price": np.exp(log_price).round(),
        "bedrooms": rng.integers(1, 6, n), "bathrooms": rng.choice([1, 1.5, 2, 2.5, 3], n),
        "sqft_living": sqft, "sqft_lot": rng.lognormal(8.9, 0.6, n).round(),
        "floors": rng.choice([1, 1.5, 2], n), "waterfront": rng.binomial(1, 0.02, n),
        "view": rng.integers(0, 5, n), "condition": rng.integers(1, 6, n), "grade": grade,
        "sqft_above": sqft * 0.8, "sqft_basement": np.where(rng.random(n) < 0.4, sqft * 0.2, 0),
        "yr_built": yr_built, "yr_renovated": np.where(rng.random(n) < 0.05, 2005, 0),
        "zipcode": zipcode, "lat": rng.uniform(47.2, 47.75, n), "long": rng.uniform(-122.4, -121.8, n),
        "sqft_living15": sqft * rng.uniform(0.8, 1.2, n), "sqft_lot15": rng.lognormal(8.9, 0.6, n),
    })
    # implausible rows the cleaning step must drop
    df.loc[0, "bedrooms"] = 33
    df.loc[1, "bathrooms"] = 0
    return df


@pytest.fixture(scope="session")
def dataset(raw_df):
    from data import add_features, clean
    df, removed = clean(raw_df)
    return add_features(df), removed
