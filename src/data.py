"""Loading, cleaning and feature engineering for the King County house sales data."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "kc_house_data.csv"

SPACE_NEEDLE = (47.6204, -122.3491)  # downtown Seattle reference point

SIZE_FEATURES = ["log_sqft_living"]
HOUSE_FEATURES = [
    "log_sqft_lot", "bedrooms", "bathrooms", "floors", "waterfront", "view", "condition", "grade",
]
ENGINEERED_FEATURES = [
    "log_sqft_living15", "log_sqft_lot15", "has_basement", "house_age", "renovated",
    "years_since_update", "lat", "long", "distance_from_space_needle",
]
NUM_FEATURES = SIZE_FEATURES + HOUSE_FEATURES + ENGINEERED_FEATURES
CAT_FEATURES = ["zipcode"]


def load_raw(path=DATA_PATH):
    return pd.read_csv(path, dtype={"zipcode": str})


def clean(df):
    """Parse dates and drop physically implausible rows. Returns (clean_df, n_removed)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%dT%H%M%S")
    keep = df["bedrooms"].between(1, 15) & (df["bathrooms"] > 0)
    return df[keep].reset_index(drop=True), int((~keep).sum())


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def add_features(df):
    df = df.copy()
    sale_year = df["date"].dt.year
    df["distance_from_space_needle"] = haversine_miles(df["lat"], df["long"], *SPACE_NEEDLE)
    df["house_age"] = (sale_year - df["yr_built"]).clip(lower=0)
    df["renovated"] = (df["yr_renovated"] > 0).astype(int)
    df["years_since_update"] = (sale_year - df[["yr_built", "yr_renovated"]].max(axis=1)).clip(lower=0)
    df["has_basement"] = (df["sqft_basement"] > 0).astype(int)
    for col in ["sqft_living", "sqft_lot", "sqft_living15", "sqft_lot15"]:
        df[f"log_{col}"] = np.log(df[col])
    df["zipcode"] = df["zipcode"].astype(str)
    return df


def load_dataset(path=DATA_PATH):
    """Raw csv -> cleaned dataframe with engineered features. Returns (df, n_removed)."""
    df, removed = clean(load_raw(path))
    return add_features(df), removed
