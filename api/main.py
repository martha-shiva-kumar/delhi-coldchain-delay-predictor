"""
Stage 5B: FastAPI Real-Time Prediction & Explainability Service (<120 ms latency).
Endpoints:
  - GET  /health         : Service & model health check
  - POST /predict        : Single-shipment delay probability, cost-optimal alert & top SHAP reasons
  - POST /predict/batch  : Batch predictions + automated PSI/KS feature drift report
"""

from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
import traceback
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
try:
    import shap
except Exception:
    import numpy as _np

    class _FallbackTreeExplainer:
        def __init__(self, model):
            self.model = model

        def shap_values(self, X):
            contrib = _np.asarray(self.model.predict(X, pred_contrib=True))
            return contrib[:, :-1]

    class _FallbackShapModule:
        TreeExplainer = _FallbackTreeExplainer

    shap = _FallbackShapModule()

from src.drift import evaluate_batch_drift, load_reference_stats
from src.preprocess import ALL_MODEL_FEATURES, clean_and_engineer

MODEL_PATH = Path("models/pipeline.joblib")
CONFIG_PATH = Path("models/threshold_config.json")

_ARTIFACTS: dict = {}

NUMERIC_INPUT_COLS = ["route_distance_km", "vehicle_age_yrs", "cargo_temp_c", "target_temp_c"]
STRING_INPUT_COLS = ["hub_id", "dispatch_ts", "scan_ts", "vehicle_type", "weather_code"]

HUMAN_LABELS = {
    "num__temp_deviation_c": "Cargo temperature deviation from SLA",
    "num__hub_dwell_mins": "Warehouse dwell time before dispatch",
    "num__is_peak_traffic": "Delhi NCR peak traffic dispatch window",
    "num__route_distance_km": "Route distance (km)",
    "num__is_congested_hub": "High-congestion Delhi hub",
    "num__vehicle_age_yrs": "Reefer vehicle age (years)",
    "num__is_fog_season": "Delhi winter fog season (Dec–Jan)",
    "num__dispatch_hour": "Dispatch hour of day",
    "num__dispatch_month": "Dispatch month",
    "num__dispatch_dayofweek": "Day of week",
    "num__target_temp_c": "Target cold-chain temperature SLA",
    "num__cargo_temp_c": "Measured cargo temperature",
    "num__was_scan_out_of_order": "Out-of-order warehouse scan anomaly",
}


def format_feature_name(raw_name: str) -> str:
    if raw_name in HUMAN_LABELS:
        return HUMAN_LABELS[raw_name]
    if raw_name.startswith("cat__hub_id_"):
        return f"Origin hub: {raw_name.replace('cat__hub_id_', '')}"
    if raw_name.startswith("cat__vehicle_type_"):
        return f"Vehicle type: {raw_name.replace('cat__vehicle_type_', '')}"
    if raw_name.startswith("cat__weather_code_"):
        return f"Weather condition: {raw_name.replace('cat__weather_code_', '')}"
    return raw_name


def normalize_input_df(records: list[dict]) -> pd.DataFrame:
    """Ensures consistent float64 and object dtypes across single and batch payloads in Pandas 3.x."""
    df = pd.DataFrame(records)
    for col in NUMERIC_INPUT_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    for col in STRING_INPUT_COLS:
        if col in df.columns:
            df[col] = df[col].astype(object)
    return df


def get_artifacts() -> dict:
    """Loads pipeline, threshold config, SHAP explainer, and drift stats once into memory."""
    if not _ARTIFACTS:
        pipeline = joblib.load(MODEL_PATH)
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = json.load(f)
        ref_stats = load_reference_stats()
        explainer = shap.TreeExplainer(pipeline.named_steps["model"])

        _ARTIFACTS["pipeline"] = pipeline
        _ARTIFACTS["config"] = config
        _ARTIFACTS["ref_stats"] = ref_stats
        _ARTIFACTS["explainer"] = explainer
    return _ARTIFACTS


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_artifacts()
    yield
    _ARTIFACTS.clear()


app = FastAPI(
    title="Delhi Cold-Chain Delivery Delay Predictor API",
    version="1.0.0",
    description="Real-time cold-chain delay risk scoring with cost-optimal alerting, SHAP reasons, and PSI/KS drift checks.",
    lifespan=lifespan,
)


class ShipmentRequest(BaseModel):
    hub_id: str = Field(..., examples=["DEL_AZADPUR"])
    dispatch_ts: str = Field(..., examples=["2025-12-15 08:30:00+05:30"])
    scan_ts: str = Field(..., examples=["2025-12-15 09:45:00+05:30"])
    route_distance_km: Optional[float] = Field(None, ge=0, le=1000, examples=[145.0])
    vehicle_type: Literal["REEFER_VAN", "REEFER_TRUCK_10T", "INSULATED_MINI"] = Field(..., examples=["REEFER_TRUCK_10T"])
    vehicle_age_yrs: Optional[float] = Field(None, ge=0, le=30, examples=[8.5])
    cargo_temp_c: Optional[float] = Field(None, ge=-40, le=45, examples=[6.8])
    target_temp_c: float = Field(..., ge=-40, le=25, examples=[2.0])
    weather_code: Literal["CLEAR", "FOG", "RAIN", "HEATWAVE"] = Field(..., examples=["FOG"])


class BatchShipmentRequest(BaseModel):
    shipments: list[ShipmentRequest] = Field(..., min_length=1, max_length=5000)


@app.get("/health")
def health_check() -> dict:
    art = get_artifacts()
    cfg = art["config"]
    return {
        "status": "healthy",
        "model_name": cfg["model_name"],
        "optimal_threshold": cfg["optimal_threshold"],
        "test_pr_auc": cfg["test_metrics"]["tuned_pr_auc"],
    }


@app.post("/predict")
def predict_single(shipment: ShipmentRequest) -> dict:
    t0 = time.perf_counter()
    art = get_artifacts()
    pipeline = art["pipeline"]
    cfg = art["config"]
    explainer = art["explainer"]
    threshold = float(cfg["optimal_threshold"])
    feature_names = cfg["feature_names"]

    try:
        raw_df = normalize_input_df([shipment.model_dump()])
        clean_df = clean_and_engineer(raw_df, sort_by_time=False)
        X = clean_df[ALL_MODEL_FEATURES]

        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]

        X_transformed = preprocessor.transform(X).astype(np.float32)
        prob_late = float(model.predict_proba(X_transformed)[0, 1])

        shap_raw = explainer.shap_values(X_transformed)
        if isinstance(shap_raw, list):
            row_shap = np.asarray(shap_raw[1])[0]
        else:
            arr = np.asarray(shap_raw)
            row_shap = arr[0, :, 1] if arr.ndim == 3 else arr[0]

        top_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        top_reasons = [
            {
                "feature": format_feature_name(feature_names[i]),
                "shap_impact": round(float(row_shap[i]), 4),
                "direction": "Increases delay risk" if row_shap[i] > 0 else "Reduces delay risk",
            }
            for i in top_idx
        ]

        is_alert = prob_late >= threshold
        if prob_late >= 0.45:
            risk_tier = "HIGH"
            action = "Dispatch standby reefer backup & prioritize hub bay clearance immediately."
        elif is_alert:
            risk_tier = "MEDIUM"
            action = "Flag shipment for proactive route monitoring & pre-cool verification."
        else:
            risk_tier = "LOW"
            action = "Standard cold-chain dispatch; no intervention required."

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "normalized_hub_id": str(clean_df["hub_id"].iloc[0]),
            "was_scan_out_of_order": bool(clean_df["was_scan_out_of_order"].iloc[0]),
            "late_probability": round(prob_late, 4),
            "optimal_threshold": threshold,
            "is_late_alert": is_alert,
            "risk_tier": risk_tier,
            "recommended_action": action,
            "top_reasons": top_reasons,
            "inference_latency_ms": latency_ms,
        }
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"Prediction error: {exc}") from exc


@app.post("/predict/batch")
def predict_batch(payload: BatchShipmentRequest) -> dict:
    t0 = time.perf_counter()
    art = get_artifacts()
    pipeline = art["pipeline"]
    cfg = art["config"]
    threshold = float(cfg["optimal_threshold"])

    try:
        raw_df = normalize_input_df([s.model_dump() for s in payload.shipments])
        clean_df = clean_and_engineer(raw_df, sort_by_time=False)
        probs = pipeline.predict_proba(clean_df[ALL_MODEL_FEATURES])[:, 1]
        alerts = (probs >= threshold).tolist()

        drift_report = evaluate_batch_drift(clean_df, art["ref_stats"])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "batch_size": len(probs),
            "alert_count": int(sum(alerts)),
            "alert_rate": round(float(np.mean(alerts)), 4),
            "optimal_threshold": threshold,
            "predictions": [
                {"late_probability": round(float(p), 4), "is_late_alert": bool(a)}
                for p, a in zip(probs, alerts)
            ],
            "drift_report": drift_report,
            "total_latency_ms": latency_ms,
        }
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"Batch prediction error: {exc}") from exc