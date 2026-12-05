"""
Stage 2: Data Cleaning, Feature Engineering & Reproducible scikit-learn Pipeline.
Fixes:
  1. Mixed UTC / IST timestamps -> unified Asia/Kolkata (IST)
  2. Out-of-order scan timestamps -> flags anomaly & prevents negative dwell leakage
  3. Mid-year hub renames -> maps legacy hub IDs to 12 canonical hubs
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_DATA_PATH = Path("data/raw_shipments.parquet")
CLEAN_DATA_PATH = Path("data/clean_shipments.parquet")

LEGACY_HUB_MAP = {
    "DEL_NORTH_OLD": "DEL_AZADPUR",
    "DEL_SOUTH_OLD": "DEL_OKHLA",
    "GGN_LEGACY_HUB": "DEL_GURUGRAM_IMT",
}

CONGESTED_HUBS = {"DEL_AZADPUR", "DEL_OKHLA", "DEL_GHAZIPUR"}

NUMERIC_FEATURES = [
    "route_distance_km",
    "vehicle_age_yrs",
    "cargo_temp_c",
    "target_temp_c",
    "temp_deviation_c",
    "hub_dwell_mins",
    "dispatch_hour",
    "dispatch_dayofweek",
    "dispatch_month",
    "is_peak_traffic",
    "is_fog_season",
    "is_congested_hub",
    "was_scan_out_of_order",
]

CATEGORICAL_FEATURES = [
    "hub_id",
    "vehicle_type",
    "weather_code",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def clean_and_engineer(df: pd.DataFrame, sort_by_time: bool = True) -> pd.DataFrame:
    """
    Cleans raw shipment records and engineers leak-free domain features.
    Works identically on the 1.5M training DataFrame and single-row API inputs.
    """
    out = df.copy()

    # 1. Normalize mixed IST (+05:30) and UTC (Z) timestamps to Asia/Kolkata
    dispatch_ist = pd.to_datetime(out["dispatch_ts"], format="ISO8601", utc=True).dt.tz_convert("Asia/Kolkata")
    scan_ist = pd.to_datetime(out["scan_ts"], format="ISO8601", utc=True).dt.tz_convert("Asia/Kolkata")

    # 2. Detect and repair out-of-order scans (scan recorded before dispatch)
    out_of_order = (scan_ist < dispatch_ist)
    out["was_scan_out_of_order"] = out_of_order.astype(np.int8)

    dwell_mins = (scan_ist - dispatch_ist).dt.total_seconds().div(60.0).astype(np.float32)
    # Set negative dwell times from out-of-order scans to NaN so imputer handles them cleanly
    dwell_mins = dwell_mins.where(~out_of_order, np.nan)
    out["hub_dwell_mins"] = dwell_mins

    # 3. Map renamed legacy hubs back to canonical 12 hubs
    hub_series = out["hub_id"].astype(str).replace(LEGACY_HUB_MAP)
    out["hub_id"] = hub_series

    # 4. Calendar & Delhi traffic/weather domain features
    hour = dispatch_ist.dt.hour.astype(np.int8)
    dayofweek = dispatch_ist.dt.day_of_week.astype(np.int8)
    month = dispatch_ist.dt.month.astype(np.int8)

    out["dispatch_hour"] = hour
    out["dispatch_dayofweek"] = dayofweek
    out["dispatch_month"] = month
    out["is_peak_traffic"] = (((hour >= 8) & (hour <= 11)) | ((hour >= 17) & (hour <= 21))).astype(np.int8)
    out["is_fog_season"] = month.isin([12, 1]).astype(np.int8)
    out["is_congested_hub"] = hub_series.isin(CONGESTED_HUBS).astype(np.int8)

    # Temperature excursion feature
    out["temp_deviation_c"] = np.abs(
        out["cargo_temp_c"].astype(np.float32) - out["target_temp_c"].astype(np.float32)
    )

    # Store normalized unix timestamp for chronological splitting
    out["dispatch_unix"] = (dispatch_ist.astype("int64") // 10**9).astype(np.int64)

    # 5. Chronological sort to prevent time-leakage in downstream train/val/test split
    if sort_by_time:
        out = out.sort_values(["dispatch_unix", "shipment_id"] if "shipment_id" in out.columns else ["dispatch_unix"], kind="mergesort").reset_index(drop=True)

    # Optimize categorical dtypes for low RAM footprint
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype("category")

    return out


def build_preprocessor() -> ColumnTransformer:
    """
    Returns an unfitted scikit-learn ColumnTransformer:
      - Numeric: median imputation + standard scaling
      - Categorical: most-frequent imputation + one-hot encoding
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


if __name__ == "__main__":
    t0 = time.perf_counter()
    print(f"Loading raw dataset from {RAW_DATA_PATH}...")
    raw_df = pd.read_parquet(RAW_DATA_PATH)

    print("Cleaning timestamps, scan order, hub names, and engineering features...")
    clean_df = clean_and_engineer(raw_df, sort_by_time=True)

    # Verification checks
    assert clean_df["hub_id"].nunique() == 12, f"Expected 12 hubs, got {clean_df['hub_id'].nunique()}"
    assert clean_df["dispatch_unix"].is_monotonic_increasing, "Dataset is not sorted chronologically!"
    non_null_dwell = clean_df["hub_dwell_mins"].dropna()
    assert (non_null_dwell >= 0).all(), "Negative dwell times remain!"

    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(CLEAN_DATA_PATH, index=False, compression="snappy")

    elapsed = time.perf_counter() - t0
    size_mb = CLEAN_DATA_PATH.stat().st_size / (1024 * 1024)
    print(f"Done in {elapsed:.1f}s | Clean shape: {clean_df.shape}")
    print(f"Canonical hubs: {clean_df['hub_id'].nunique()} | Out-of-order scans flagged: {clean_df['was_scan_out_of_order'].mean():.2%}")
    print(f"Saved to {CLEAN_DATA_PATH} ({size_mb:.1f} MB)")