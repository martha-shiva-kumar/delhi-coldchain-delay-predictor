"""
Stage 5C: Streamlit Operations Dashboard for Delhi NCR Cold-Chain Staff.
Connects to the FastAPI backend for live delay risk scoring, SHAP explanations,
and batch PSI/KS drift monitoring.
"""

import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
CONFIG_PATH = Path("models/threshold_config.json")
SHAP_IMG_PATH = Path("models/shap_global_importance.png")

st.set_page_config(
    page_title="Delhi Cold-Chain Delay Predictor",
    page_icon="❄️",
    layout="wide",
)


def render_markdown_table(df: pd.DataFrame) -> None:
    """Renders a DataFrame as a clean Markdown table without requiring pyarrow."""
    if df.empty:
        st.info("No records to display.")
        return
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    st.markdown("\n".join(lines))


st.title("❄️ Delhi NCR Cold-Chain Delivery Delay Predictor")
st.caption("Real-time SLA risk scoring, cost-optimized alerting (INR 8,000 FN vs INR 1,000 FP), SHAP explanations & drift monitoring.")

# Sidebar: Model Telemetry & Health
with st.sidebar:
    st.header("System Telemetry")
    try:
        health = requests.get(f"{API_URL}/health", timeout=2).json()
        st.success(f"API Status: {health['status'].upper()}")
        st.metric("Active Model", health["model_name"])
        st.metric("Optimal Alert Threshold", f"{health['optimal_threshold']:.2f}")
        st.metric("Held-Out Test PR-AUC", f"{health['test_pr_auc']:.4f}")
    except Exception:
        st.error(f"FastAPI offline at {API_URL}. Start uvicorn first.")

    if CONFIG_PATH.exists():
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        st.divider()
        st.subheader("Business Cost Impact")
        st.write(f"**Gain vs Baseline:** +{cfg['test_metrics']['relative_improvement_pct']}%")
        st.write(f"**Test Recall @ {cfg['optimal_threshold']:.2f}:** {cfg['test_metrics']['recall_at_opt_thresh']:.1%}")
        savings = cfg["test_metrics"]["test_cost_default_050_inr"] - cfg["test_metrics"]["test_cost_optimal_inr"]
        st.write(f"**Test Cost Saved:** INR {savings:,.0f}")

tab1, tab2, tab3 = st.tabs(["🚚 Single Shipment Risk Check", "📊 Global Model Insights", "📡 Batch Scoring & Drift Monitor"])

with tab1:
    st.subheader("Evaluate Dispatch Risk")
    col1, col2, col3 = st.columns(3)

    with col1:
        hub_id = st.selectbox(
            "Origin Hub (supports legacy aliases)",
            [
                "DEL_AZADPUR", "DEL_OKHLA", "DEL_GHAZIPUR", "DEL_NARELA",
                "DEL_BAWANA", "DEL_DWARKA", "DEL_ROHINI", "DEL_NOIDA_SEC63",
                "DEL_GURUGRAM_IMT", "DEL_FARIDABAD", "DEL_SONIPAT", "DEL_KUNDLI",
                "DEL_NORTH_OLD", "DEL_SOUTH_OLD", "GGN_LEGACY_HUB",
            ],
        )
        vehicle_type = st.selectbox("Vehicle Type", ["REEFER_VAN", "REEFER_TRUCK_10T", "INSULATED_MINI"])
        weather_code = st.selectbox("Delhi Weather Forecast", ["CLEAR", "FOG", "RAIN", "HEATWAVE"], index=1)

    with col2:
        dispatch_ts = st.text_input("Dispatch Timestamp (IST or UTC)", value="2025-12-20 08:30:00+05:30")
        scan_ts = st.text_input("Warehouse Scan Timestamp", value="2025-12-20 10:15:00+05:30")
        route_distance_km = st.number_input("Route Distance (km)", min_value=5.0, max_value=500.0, value=165.0, step=5.0)

    with col3:
        vehicle_age_yrs = st.number_input("Vehicle Age (years)", min_value=0.0, max_value=20.0, value=8.5, step=0.5)
        target_temp_c = st.selectbox("Target Temp SLA (°C)", [-18.0, 2.0, 4.0, 8.0], index=1)
        cargo_temp_c = st.number_input("Current Cargo Sensor Temp (°C)", min_value=-30.0, max_value=35.0, value=6.4, step=0.2)

    if st.button("Predict Delivery Delay Risk", type="primary"):
        payload = {
            "hub_id": hub_id,
            "dispatch_ts": dispatch_ts,
            "scan_ts": scan_ts,
            "route_distance_km": route_distance_km,
            "vehicle_type": vehicle_type,
            "vehicle_age_yrs": vehicle_age_yrs,
            "cargo_temp_c": cargo_temp_c,
            "target_temp_c": target_temp_c,
            "weather_code": weather_code,
        }
        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
            resp.raise_for_status()
            res = resp.json()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Late Probability", f"{res['late_probability']:.1%}")
            m2.metric("Risk Tier", res["risk_tier"])
            m3.metric("Alert Triggered", "YES (Send Backup)" if res["is_late_alert"] else "NO (Normal)")
            m4.metric("API Latency", f"{res['inference_latency_ms']} ms")

            if res["is_late_alert"]:
                st.warning(f"**Recommended Action:** {res['recommended_action']}")
            else:
                st.success(f"**Recommended Action:** {res['recommended_action']}")

            if res["was_scan_out_of_order"]:
                st.info("Note: Warehouse scan timestamp preceded dispatch timestamp; auto-repaired by pipeline.")

            st.markdown("#### Top 3 SHAP Risk Drivers for This Shipment")
            render_markdown_table(pd.DataFrame(res["top_reasons"]))
        except Exception as e:
            st.error(f"Prediction failed: {e}")

with tab2:
    st.subheader("Global SHAP Feature Importance & Model Benchmark")
    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        if SHAP_IMG_PATH.exists():
            st.image(str(SHAP_IMG_PATH), caption="Top Global Delay Drivers (Mean |SHAP|)")
    with c_right:
        if CONFIG_PATH.exists():
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            bench_rows = [
                {"Model": k, "Val PR-AUC": v["val_pr_auc"], "Val ROC-AUC": v["val_roc_auc"]}
                for k, v in cfg["validation_benchmark"].items()
            ]
            st.markdown("#### 4-Model Validation Benchmark")
            render_markdown_table(pd.DataFrame(bench_rows))

with tab3:
    st.subheader("Batch Scoring & Feature Drift Check (PSI + KS-Test)")
    st.write("Test live batch scoring and drift detection on sample Delhi NCR shipments.")
    n_sample = st.slider("Sample Batch Size", min_value=20, max_value=200, value=50, step=10)
    if st.button("Run Batch Inference & Drift Audit"):
        sample_df = pd.read_parquet("data/raw_shipments.parquet" if Path("data/raw_shipments.parquet").exists() else "data/sample_shipments.parquet").sample(n=n_sample, random_state=42)
        batch_input_df = sample_df.drop(columns=["shipment_id", "is_late"]).astype(object)
        records = batch_input_df.where(pd.notnull(batch_input_df), None).to_dict(orient="records")
        try:
            resp = requests.post(f"{API_URL}/predict/batch", json={"shipments": records}, timeout=15)
            resp.raise_for_status()
            batch_res = resp.json()

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Batch Size", batch_res["batch_size"])
            b2.metric("Alerts Triggered", f"{batch_res['alert_count']} ({batch_res['alert_rate']:.1%})")
            b3.metric("Drift Status", batch_res["drift_report"]["overall_status"])
            b4.metric("Max Numeric PSI", batch_res["drift_report"]["max_numeric_psi"])

            drift_rows = [
                {"Feature": feat, **metrics}
                for feat, metrics in batch_res["drift_report"]["features"].items()
            ]
            render_markdown_table(pd.DataFrame(drift_rows))
        except Exception as e:
            st.error(f"Batch check failed: {e}")