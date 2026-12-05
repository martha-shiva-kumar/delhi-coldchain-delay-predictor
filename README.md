# Delhi NCR Cold-Chain Delivery Delay Predictor

An end-to-end Machine Learning system that predicts cold-chain SLA delivery delays across **12 Delhi NCR logistics hubs** (`1.5M` shipment records), optimizes intervention decisions around asymmetric business costs, serves sub-120 ms real-time predictions with per-shipment **SHAP** explanations, and monitors live data drift via **PSI & Kolmogorov-Smirnov tests**.

## System Architecture

    Raw Shipments (1.5M rows: mixed IST/UTC, legacy hub aliases, out-of-order scans)
           |
           v
    [ src/preprocess.py ] --> Canonicalize hubs, repair scan order, engineer 13 features
           |
           v
    [ src/train.py ]      --> Chronological 70/15/15 split -> 4-Model Benchmark -> Tuned LightGBM
           |                  + Cost-Matrix Threshold (0.11) + SHAP TreeExplainer + Drift Stats
           v
    [ api/main.py ]       --> FastAPI (<120 ms /predict & /predict/batch + live SHAP & PSI/KS)
           |
           v
    [ app/streamlit_app.py ] -> Operations Dashboard (Risk Triage, SHAP Drivers, Drift Monitor)

## Key Results & Business Impact

| Metric / Benchmark | Result |
| :--- | :--- |
| **Dataset Scale** | `1,500,000` cold-chain shipments (`18.62%` late rate) |
| **Baseline (Logistic Regression) Test PR-AUC** | `0.4607` |
| **Tuned LightGBM Test PR-AUC** | **`0.5962` (`+29.41%` relative gain**, target `>= +20%`) |
| **Business Cost Matrix** | Missed Delay (`FN`): **INR 8,000** vs. False Alert (`FP`): **INR 1,000** |
| **Cost-Optimal Alert Threshold** | **`0.11`** (vs. default `0.50`) |
| **Test Recall @ `0.11`** | **`83.7%`** |
| **Test Set Cost Reduction** | INR `258.38M` (`@0.50`) -> **INR `125.92M` (`@0.11`) — Saves INR `132.46M`** |
| **Single-Shipment API Latency** | **`< 120 ms`** (including live per-row SHAP top-3 driver extraction) |

## Quickstart

### Local Execution (Conda / Python 3.11)

    conda activate yuvaintern-ml
    python -m pytest -v

    # Terminal 1: FastAPI inference backend
    uvicorn api.main:app --host 127.0.0.1 --port 8000

    # Terminal 2: Streamlit operations dashboard
    streamlit run app/streamlit_app.py

- **Operations Dashboard:** `http://localhost:8501`
- **Interactive API Docs:** `http://127.0.0.1:8000/docs`

### Containerized Deployment (Docker Compose)

    docker compose up --build

## Visual Walkthrough & Model Diagnostics

### 1. Model Benchmark & Asymmetric Cost-Matrix Optimization
![Model Benchmark and Cost Curve](assets/model_and_cost_performance.png)

### 2. Global Delay Drivers (SHAP TreeExplainer)
![Global SHAP Feature Importance](models/shap_global_importance.png)

### 3. Live Operations Dashboard (Single-Shipment Triage & Drift Monitor)
| Single-Shipment Risk & Live SHAP Drivers | Batch Scoring & PSI/KS Drift Audit |
| :---: | :---: |
| ![Single Shipment Risk Check](assets/dashboard_risk_check.png) | ![Batch Drift Monitor](assets/dashboard_drift_monitor.png) |
