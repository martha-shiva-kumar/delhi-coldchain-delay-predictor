"""
Stage 6A: Automated Pytest Suite for Cold-Chain ML Pipeline, Drift Monitor & FastAPI Service.
Covers:
  1. Legacy hub renaming, mixed IST/UTC timestamps & out-of-order scan repair
  2. PSI + KS-test feature drift detection (stable vs. drifted batches)
  3. FastAPI /health, /predict, and /predict/batch endpoints (including missing sensor inputs)
  4. Real-time inference latency SLA (< 120 ms)
"""

import time
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from api.main import app
from src.drift import evaluate_batch_drift, load_reference_stats
from src.preprocess import ALL_MODEL_FEATURES, clean_and_engineer


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        test_client.get("/health")
        yield test_client


def test_clean_and_engineer_repairs_defects():
    raw = pd.DataFrame([
        {
            "hub_id": "DEL_NORTH_OLD",  # Legacy hub name -> DEL_AZADPUR
            "dispatch_ts": "2025-05-10 09:00:00+05:30",  # IST string
            "scan_ts": "2025-05-10 08:40:00+05:30",      # Out-of-order scan (before dispatch)
            "route_distance_km": 120.0,
            "vehicle_type": "REEFER_VAN",
            "vehicle_age_yrs": 4.0,
            "cargo_temp_c": 3.5,
            "target_temp_c": 2.0,
            "weather_code": "CLEAR",
        },
        {
            "hub_id": "GGN_LEGACY_HUB",  # Legacy hub name -> DEL_GURUGRAM_IMT
            "dispatch_ts": "2025-06-15T04:00:00Z",       # UTC string
            "scan_ts": "2025-06-15T05:15:00Z",           # 75 mins dwell
            "route_distance_km": 180.0,
            "vehicle_type": "REEFER_TRUCK_10T",
            "vehicle_age_yrs": 9.0,
            "cargo_temp_c": 7.0,
            "target_temp_c": 2.0,
            "weather_code": "HEATWAVE",
        },
    ])

    clean = clean_and_engineer(raw, sort_by_time=True)
    assert list(clean["hub_id"]) == ["DEL_AZADPUR", "DEL_GURUGRAM_IMT"]
    assert bool(clean["was_scan_out_of_order"].iloc[0]) is True
    assert bool(clean["was_scan_out_of_order"].iloc[1]) is False
    assert np.isnan(clean["hub_dwell_mins"].iloc[0])
    assert clean["hub_dwell_mins"].iloc[1] == pytest.approx(75.0)
    assert set(ALL_MODEL_FEATURES).issubset(set(clean.columns))


def test_drift_monitor_detects_shift():
    ref_stats = load_reference_stats()

    drifted = pd.DataFrame({
        "route_distance_km": np.full(100, 340.0),
        "hub_dwell_mins": np.full(100, 260.0),
        "temp_deviation_c": np.full(100, 14.5),
        "vehicle_age_yrs": np.full(100, 11.8),
        "hub_id": ["DEL_AZADPUR"] * 100,
        "vehicle_type": ["REEFER_TRUCK_10T"] * 100,
        "weather_code": ["FOG"] * 100,
    })

    report = evaluate_batch_drift(drifted, ref_stats)
    assert report["overall_status"] == "SIGNIFICANT_DRIFT"
    assert report["max_numeric_psi"] >= 0.25


def test_api_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert 0.0 < body["optimal_threshold"] < 1.0
    assert body["test_pr_auc"] > 0.50


def test_api_predict_single_and_latency(client: TestClient):
    payload = {
        "hub_id": "DEL_AZADPUR",
        "dispatch_ts": "2025-12-20 08:30:00+05:30",
        "scan_ts": "2025-12-20 10:15:00+05:30",
        "route_distance_km": 185.0,
        "vehicle_type": "REEFER_TRUCK_10T",
        "vehicle_age_yrs": 9.5,
        "cargo_temp_c": 7.2,
        "target_temp_c": 2.0,
        "weather_code": "FOG",
    }

    client.post("/predict", json=payload)

    t0 = time.perf_counter()
    resp = client.post("/predict", json=payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert resp.status_code == 200
    data = resp.json()
    assert data["is_late_alert"] is True
    assert data["risk_tier"] in {"MEDIUM", "HIGH"}
    assert len(data["top_reasons"]) == 3
    assert data["inference_latency_ms"] < 120.0
    assert elapsed_ms < 120.0


def test_api_predict_handles_missing_values(client: TestClient):
    payload = {
        "hub_id": "DEL_SOUTH_OLD",
        "dispatch_ts": "2025-04-12T11:00:00Z",
        "scan_ts": "2025-04-12T11:30:00Z",
        "route_distance_km": None,
        "vehicle_type": "INSULATED_MINI",
        "vehicle_age_yrs": None,
        "cargo_temp_c": None,
        "target_temp_c": 4.0,
        "weather_code": "CLEAR",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["normalized_hub_id"] == "DEL_OKHLA"


def test_api_predict_batch_with_nulls(client: TestClient):
    shipments = [
        {
            "hub_id": "DEL_OKHLA",
            "dispatch_ts": "2025-08-14 09:00:00+05:30",
            "scan_ts": "2025-08-14 09:35:00+05:30",
            "route_distance_km": 45.0 if i % 3 != 0 else None,
            "vehicle_type": "REEFER_VAN",
            "vehicle_age_yrs": 3.5,
            "cargo_temp_c": 2.3 if i % 4 != 0 else None,
            "target_temp_c": 2.0,
            "weather_code": "RAIN",
        }
        for i in range(25)
    ]
    resp = client.post("/predict/batch", json={"shipments": shipments})
    assert resp.status_code == 200
    body = resp.json()
    assert body["batch_size"] == 25
    assert len(body["predictions"]) == 25
    assert "overall_status" in body["drift_report"]
