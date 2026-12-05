"""
Stage 1: Generate 1.5M realistic Delhi cold-chain shipment records
with intentional real-world data issues:
  1. Mixed timezones (IST +05:30 and UTC Z)
  2. Out-of-order warehouse scan timestamps (~5%)
  3. Mid-year hub renames for 3 hubs (before 2025-07-01)
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd

N_ROWS = 1_500_000
SEED = 42
OUTPUT_PATH = Path("data/raw_shipments.parquet")

CANONICAL_HUBS = [
    "DEL_OKHLA", "DEL_AZADPUR", "DEL_GHAZIPUR", "DEL_NARELA",
    "DEL_BAWANA", "DEL_DWARKA", "DEL_ROHINI", "DEL_NOIDA_SEC63",
    "DEL_GURUGRAM_IMT", "DEL_FARIDABAD", "DEL_SONIPAT", "DEL_KUNDLI",
]

REBRAND_CUTOFF_UNIX = int(pd.Timestamp("2025-07-01 00:00:00", tz="UTC").timestamp())
LEGACY_NAME_BEFORE_CUTOFF = {
    "DEL_AZADPUR": "DEL_NORTH_OLD",
    "DEL_OKHLA": "DEL_SOUTH_OLD",
    "DEL_GURUGRAM_IMT": "GGN_LEGACY_HUB",
}

VEHICLE_TYPES = ["REEFER_VAN", "REEFER_TRUCK_10T", "INSULATED_MINI"]


def generate_dataset(n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    print(f"Generating {n_rows:,} cold-chain shipment records...")

    # 1. Chronological timestamps across full year 2025 (UTC unix seconds)
    start_ts = int(pd.Timestamp("2025-01-01 00:00:00", tz="UTC").timestamp())
    end_ts = int(pd.Timestamp("2025-12-31 23:59:59", tz="UTC").timestamp())
    dispatch_unix = rng.integers(start_ts, end_ts, size=n_rows, dtype=np.int64)

    # True warehouse dwell time in minutes (5 to 300 mins, right-skewed)
    true_dwell_mins = np.clip(rng.gamma(shape=2.5, scale=22.0, size=n_rows), 5, 300).astype(np.float32)
    scan_unix = dispatch_unix + (true_dwell_mins * 60).astype(np.int64)

    # 2. Core categorical & numerical features
    hub_idx = rng.integers(0, len(CANONICAL_HUBS), size=n_rows)
    hub_arr = np.array(CANONICAL_HUBS, dtype=object)[hub_idx]

    vehicle_arr = rng.choice(VEHICLE_TYPES, size=n_rows, p=[0.45, 0.35, 0.20])
    route_distance_km = np.clip(rng.gamma(shape=3.0, scale=35.0, size=n_rows), 8, 350).astype(np.float32)
    vehicle_age_yrs = np.round(rng.uniform(0.5, 12.0, size=n_rows), 1).astype(np.float32)

    # Temperature SLA & sensor reading
    target_temp_c = rng.choice(
        np.array([-18.0, 2.0, 4.0, 8.0], dtype=np.float32),
        size=n_rows,
        p=[0.25, 0.35, 0.25, 0.15],
    )
    temp_noise = rng.normal(loc=0.0, scale=1.6, size=n_rows).astype(np.float32)
    excursion_mask = rng.random(n_rows) < 0.09
    temp_noise[excursion_mask] += rng.uniform(3.8, 8.5, size=excursion_mask.sum()).astype(np.float32)
    cargo_temp_c = np.round(target_temp_c + temp_noise, 1).astype(np.float32)
    temp_dev = np.abs(cargo_temp_c - target_temp_c)

    # Extract IST hour and month for Delhi weather & traffic signal
    dispatch_ist = pd.to_datetime(dispatch_unix, unit="s", utc=True).tz_convert("Asia/Kolkata")
    ist_hour = dispatch_ist.hour.to_numpy()
    ist_month = dispatch_ist.month.to_numpy()

    # Seasonal Delhi weather: FOG in Dec/Jan, HEATWAVE in May/Jun, RAIN in Jul/Aug/Sep
    weather_arr = np.full(n_rows, "CLEAR", dtype=object)
    u = rng.random(n_rows)
    winter = np.isin(ist_month, [12, 1])
    monsoon = np.isin(ist_month, [7, 8, 9])
    summer = np.isin(ist_month, [5, 6])

    weather_arr[winter & (u < 0.45)] = "FOG"
    weather_arr[monsoon & (u < 0.38)] = "RAIN"
    weather_arr[summer & (u < 0.35)] = "HEATWAVE"
    weather_arr[~(winter | monsoon | summer) & (u < 0.08)] = "RAIN"

    # 3. Ground-truth late delivery probability (realistic non-linear operational interactions)
    is_peak = ((ist_hour >= 8) & (ist_hour <= 11)) | ((ist_hour >= 17) & (ist_hour <= 21))
    is_fog_window = (weather_arr == "FOG") & ((ist_hour <= 9) | (ist_hour >= 22))
    is_congested_hub = np.isin(hub_arr, ["DEL_AZADPUR", "DEL_OKHLA", "DEL_GHAZIPUR"])
    old_truck_long_route = (vehicle_age_yrs > 7.5) & (route_distance_km > 150)
    heatwave_temp_breach = (weather_arr == "HEATWAVE") & (temp_dev > 3.2)
    dwell_peak_bottleneck = (true_dwell_mins > 85.0) & is_peak
    frozen_excursion = (target_temp_c < 0) & (temp_dev > 3.5)

    logit = (
        -3.55
        + 0.0025 * route_distance_km
        + 0.0095 * true_dwell_mins
        + 2.45 * is_fog_window.astype(np.float32)
        + 0.75 * (weather_arr == "RAIN").astype(np.float32)
        + 1.65 * (temp_dev > 3.5).astype(np.float32)
        + 1.95 * heatwave_temp_breach.astype(np.float32)
        + 1.65 * (is_congested_hub & is_peak).astype(np.float32)
        + 1.55 * old_truck_long_route.astype(np.float32)
        + 1.45 * dwell_peak_bottleneck.astype(np.float32)
        + 1.35 * frozen_excursion.astype(np.float32)
        + 0.30 * (vehicle_arr == "REEFER_TRUCK_10T").astype(np.float32)
        + rng.normal(0, 0.30, size=n_rows).astype(np.float32)
    )
    prob_late = 1.0 / (1.0 + np.exp(-logit))
    is_late = (rng.random(n_rows) < prob_late).astype(np.int8)

    # 4. Inject Defect #1: Out-of-order scans (~5% recorded before dispatch_ts)
    bad_scan_mask = rng.random(n_rows) < 0.05
    scan_unix[bad_scan_mask] = dispatch_unix[bad_scan_mask] - rng.integers(
        300, 3600, size=bad_scan_mask.sum(), dtype=np.int64
    )

    # 5. Inject Defect #2: Mid-year hub rebrand (legacy names before 2025-07-01)
    pre_rebrand = dispatch_unix < REBRAND_CUTOFF_UNIX
    for canonical, legacy in LEGACY_NAME_BEFORE_CUTOFF.items():
        hub_arr[pre_rebrand & (hub_arr == canonical)] = legacy

    # 6. Inject Defect #3: Mixed timezones (60% IST strings, 40% UTC strings)
    print("Formatting mixed IST/UTC timestamps...")
    is_utc_row = rng.random(n_rows) < 0.40

    def format_mixed_tz(unix_arr: np.ndarray, utc_mask: np.ndarray) -> np.ndarray:
        out = np.empty(len(unix_arr), dtype=object)
        utc_idx = np.where(utc_mask)[0]
        ist_idx = np.where(~utc_mask)[0]

        out[utc_idx] = (
            pd.to_datetime(unix_arr[utc_idx], unit="s", utc=True)
            .strftime("%Y-%m-%dT%H:%M:%SZ")
            .to_numpy()
        )
        out[ist_idx] = (
            pd.to_datetime(unix_arr[ist_idx], unit="s", utc=True)
            .tz_convert("Asia/Kolkata")
            .strftime("%Y-%m-%d %H:%M:%S+05:30")
            .to_numpy()
        )
        return out

    dispatch_ts_str = format_mixed_tz(dispatch_unix, is_utc_row)
    scan_ts_str = format_mixed_tz(scan_unix, is_utc_row)

    # 7. Inject realistic missing values (~2% distance, ~1.5% vehicle age, ~1% temp)
    route_distance_km[rng.random(n_rows) < 0.02] = np.nan
    vehicle_age_yrs[rng.random(n_rows) < 0.015] = np.nan
    cargo_temp_c[rng.random(n_rows) < 0.01] = np.nan

    # 8. Assemble DataFrame
    df = pd.DataFrame({
        "shipment_id": np.arange(1, n_rows + 1, dtype=np.int32),
        "hub_id": pd.Categorical(hub_arr),
        "dispatch_ts": dispatch_ts_str,
        "scan_ts": scan_ts_str,
        "route_distance_km": route_distance_km,
        "vehicle_type": pd.Categorical(vehicle_arr),
        "vehicle_age_yrs": vehicle_age_yrs,
        "cargo_temp_c": cargo_temp_c,
        "target_temp_c": target_temp_c,
        "weather_code": pd.Categorical(weather_arr),
        "is_late": is_late,
    })

    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s | Shape: {df.shape} | Late rate: {df['is_late'].mean():.2%}")
    print(f"Unique hub names (including 3 legacy): {df['hub_id'].nunique()}")
    return df


if __name__ == "__main__":
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset()
    df.to_parquet(OUTPUT_PATH, index=False, compression="snappy")
    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved to {OUTPUT_PATH} ({size_mb:.1f} MB)")