"""
Stages 3 & 4: Chronological Split, 4-Model Benchmark, RandomizedSearchCV Tuning,
Business Cost-Matrix Threshold Optimization, SHAP Explainability & Drift Reference Stats.
"""

import json
from pathlib import Path
import time
import warnings

import joblib
from lightgbm import LGBMClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocess import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    build_preprocessor,
)

warnings.filterwarnings("ignore", category=UserWarning)

CLEAN_DATA_PATH = Path("data/clean_shipments.parquet")
MODEL_PATH = Path("models/pipeline.joblib")
CONFIG_PATH = Path("models/threshold_config.json")
SHAP_PLOT_PATH = Path("models/shap_global_importance.png")
DRIFT_REF_PATH = Path("data/reference_stats.json")

SEED = 42
COST_FN = 8000.0  # Missed late shipment -> spoiled cold-chain cargo + SLA penalty (INR)
COST_FP = 1000.0  # False alert -> proactive dispatch / standby vehicle check (INR)


def extract_positive_shap(shap_values) -> np.ndarray:
    """Normalizes SHAP output across binary classifier versions into a 2D (n_samples, n_features) array."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1], dtype=np.float32)
    arr = np.asarray(shap_values, dtype=np.float32)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def find_optimal_cost_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
) -> dict:
    """Sweeps thresholds from 0.05 to 0.95 on validation predictions to minimize total business cost."""
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    best_thresh = 0.50
    min_cost = float("inf")
    default_cost = 0.0

    for t in thresholds:
        preds = (y_prob >= t).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        total_cost = (fn * cost_fn) + (fp * cost_fp)
        if np.isclose(t, 0.50):
            default_cost = float(total_cost)
        if total_cost < min_cost:
            min_cost = float(total_cost)
            best_thresh = float(t)

    return {
        "optimal_threshold": best_thresh,
        "val_min_cost_inr": min_cost,
        "val_default_050_cost_inr": default_cost,
        "val_cost_savings_inr": default_cost - min_cost,
    }


def export_drift_reference(train_df: pd.DataFrame, output_path: Path = DRIFT_REF_PATH) -> None:
    """Saves training feature distributions (decile bin edges + category shares) for Stage 5 PSI/KS drift checks."""
    ref = {"numeric": {}, "categorical": {}, "sample_values": {}}
    tracked_num = ["route_distance_km", "hub_dwell_mins", "temp_deviation_c", "vehicle_age_yrs"]

    for col in tracked_num:
        series = train_df[col].dropna().astype(np.float64)
        quantiles = np.linspace(0.0, 1.0, 11)
        edges = np.unique(np.quantile(series, quantiles))
        edges[0] = -np.inf
        edges[-1] = np.inf
        counts, _ = np.histogram(series, bins=edges)
        props = np.clip(counts / counts.sum(), 1e-6, 1.0)
        ref["numeric"][col] = {
            "bin_edges": [None if np.isinf(x) else float(x) for x in edges],
            "expected_props": [float(p) for p in props],
            "mean": float(series.mean()),
            "std": float(series.std()),
        }
        rng = np.random.default_rng(SEED)
        sample = rng.choice(series.to_numpy(), size=min(5000, len(series)), replace=False)
        ref["sample_values"][col] = [round(float(v), 3) for v in sample]

    for col in CATEGORICAL_FEATURES:
        vc = train_df[col].astype(str).value_counts(normalize=True)
        ref["categorical"][col] = {str(k): float(v) for k, v in vc.items()}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ref, f, indent=2)


def main() -> None:
    t0 = time.perf_counter()
    print(f"Loading cleaned dataset from {CLEAN_DATA_PATH}...")
    df = pd.read_parquet(CLEAN_DATA_PATH)
    assert df["dispatch_unix"].is_monotonic_increasing, "Dataset must be sorted chronologically!"

    # 1. Leak-free chronological split: 70% Train / 15% Validation / 15% Test
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    X_train, y_train = train_df[ALL_MODEL_FEATURES], train_df["is_late"].to_numpy()
    X_val, y_val = val_df[ALL_MODEL_FEATURES], val_df["is_late"].to_numpy()
    X_test, y_test = test_df[ALL_MODEL_FEATURES], test_df["is_late"].to_numpy()

    print(f"Chronological Split -> Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    export_drift_reference(train_df)
    print(f"Saved drift reference stats to {DRIFT_REF_PATH}")

    # 2. Fit preprocessing pipeline ONLY on training data
    print("Fitting scikit-learn ColumnTransformer on training split...")
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train).astype(np.float32)
    X_val_t = preprocessor.transform(X_val).astype(np.float32)
    X_test_t = preprocessor.transform(X_test).astype(np.float32)
    feature_names = list(preprocessor.get_feature_names_out())
    print(f"Transformed feature count: {len(feature_names)}")

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos = neg_count / max(pos_count, 1)

    xgb_device = "cpu"
    try:
        probe = XGBClassifier(n_estimators=2, tree_method="hist", device="cuda")
        probe.fit(X_train_t[:100], y_train[:100])
        xgb_device = "cuda"
    except Exception:
        xgb_device = "cpu"
    print(f"XGBoost device selected: {xgb_device.upper()}")

    # 3. Train & benchmark 4 models
    models = {
        "LogisticRegression (Baseline)": LogisticRegression(
            max_iter=300, class_weight="balanced", random_state=SEED
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=60,
            max_depth=12,
            min_samples_leaf=60,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=220,
            max_depth=6,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos,
            tree_method="hist",
            device=xgb_device,
            eval_metric="aucpr",
            random_state=SEED,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=250,
            num_leaves=47,
            learning_rate=0.06,
            min_child_samples=100,
            reg_alpha=1.0,
            reg_lambda=5.0,
            subsample_for_bin=250_000,
            n_jobs=-1,
            random_state=SEED,
            verbose=-1,
        ),
    }

    val_results = {}
    print("\n--- Validation Benchmark (4 Models) ---")
    for name, clf in models.items():
        m_t0 = time.perf_counter()
        clf.fit(X_train_t, y_train)
        val_probs = clf.predict_proba(X_val_t)[:, 1]
        pr_auc = float(average_precision_score(y_val, val_probs))
        roc_auc = float(roc_auc_score(y_val, val_probs))
        val_results[name] = {"val_pr_auc": pr_auc, "val_roc_auc": roc_auc}
        print(f"{name:<32} | Val PR-AUC: {pr_auc:.4f} | Val ROC-AUC: {roc_auc:.4f} | Time: {time.perf_counter() - m_t0:.1f}s")

    # 4. Tune LightGBM across full-season chronological training sample
    print("\n--- Tuning Best Model (LightGBM) with RandomizedSearchCV ---")
    tune_t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    tune_idx = np.sort(rng.choice(len(X_train_t), size=450_000, replace=False))
    X_tune = X_train_t[tune_idx]
    y_tune = y_train[tune_idx]

    param_dist = {
        "n_estimators": [250, 350, 450],
        "num_leaves": [31, 47, 63],
        "learning_rate": [0.04, 0.06, 0.08],
        "min_child_samples": [80, 120, 180],
        "subsample": [0.85, 1.0],
        "colsample_bytree": [0.8, 0.95],
    }

    base_lgbm = LGBMClassifier(
        reg_alpha=1.0,
        reg_lambda=5.0,
        subsample_freq=1,
        subsample_for_bin=250_000,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )
    tscv = TimeSeriesSplit(n_splits=3)
    search = RandomizedSearchCV(
        estimator=base_lgbm,
        param_distributions=param_dist,
        n_iter=6,
        scoring="average_precision",
        cv=tscv,
        random_state=SEED,
        n_jobs=1,
        verbose=1,
    )
    search.fit(X_tune, y_tune)
    best_model = search.best_estimator_
    print(f"Tuning done in {time.perf_counter() - tune_t0:.1f}s | Best params: {search.best_params_}")

    # Refit best tuned model on full 1.05M training split
    best_model.fit(X_train_t, y_train)

    # 5. Held-out Test Set Evaluation (Verify >= 20% gain over baseline)
    baseline_test_probs = models["LogisticRegression (Baseline)"].predict_proba(X_test_t)[:, 1]
    tuned_test_probs = best_model.predict_proba(X_test_t)[:, 1]

    baseline_test_pr_auc = float(average_precision_score(y_test, baseline_test_probs))
    tuned_test_pr_auc = float(average_precision_score(y_test, tuned_test_probs))
    pct_gain = ((tuned_test_pr_auc - baseline_test_pr_auc) / baseline_test_pr_auc) * 100.0

    print("\n--- Held-Out Test Set Verification ---")
    print(f"Baseline (Logistic Regression) Test PR-AUC : {baseline_test_pr_auc:.4f}")
    print(f"Tuned LightGBM Test PR-AUC                 : {tuned_test_pr_auc:.4f}")
    print(f"Relative Improvement over Baseline         : +{pct_gain:.2f}% (Target: >= +20.0%)")
    assert pct_gain >= 20.0, f"Model gain {pct_gain:.2f}% did not exceed 20% target!"

    # 6. Business Cost-Matrix Threshold Optimization
    val_tuned_probs = best_model.predict_proba(X_val_t)[:, 1]
    cost_summary = find_optimal_cost_threshold(y_val, val_tuned_probs)
    opt_thresh = cost_summary["optimal_threshold"]

    test_preds_opt = (tuned_test_probs >= opt_thresh).astype(np.int8)
    test_preds_050 = (tuned_test_probs >= 0.50).astype(np.int8)

    tn_o, fp_o, fn_o, tp_o = confusion_matrix(y_test, test_preds_opt).ravel()
    tn_d, fp_d, fn_d, tp_d = confusion_matrix(y_test, test_preds_050).ravel()

    test_cost_opt = float((fn_o * COST_FN) + (fp_o * COST_FP))
    test_cost_050 = float((fn_d * COST_FN) + (fp_d * COST_FP))

    print("\n--- Business Cost-Matrix Threshold Decision ---")
    print(f"Assumed Costs -> Missed Late Shipment (FN): INR {COST_FN:,.0f} | False Alert (FP): INR {COST_FP:,.0f}")
    print(f"Optimal Decision Threshold                 : {opt_thresh:.2f} (vs default 0.50)")
    print(f"Test Precision: {precision_score(y_test, test_preds_opt):.3f} | Recall: {recall_score(y_test, test_preds_opt):.3f} | F1: {f1_score(y_test, test_preds_opt):.3f}")
    print(f"Test Cost @ 0.50: INR {test_cost_050:,.0f} -> Test Cost @ {opt_thresh:.2f}: INR {test_cost_opt:,.0f} (Saves INR {test_cost_050 - test_cost_opt:,.0f})")

    # 7. Global SHAP Explainability
    print("\nComputing global SHAP feature importance...")
    explainer = shap.TreeExplainer(best_model)
    shap_sample = X_test_t[:5000]
    shap_vals = extract_positive_shap(explainer.shap_values(shap_sample))
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)

    shap_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    print("Top 8 Global Delay Drivers (Mean |SHAP|):")
    print(shap_df.head(8).to_string(index=False))

    SHAP_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    top12 = shap_df.head(12).iloc[::-1]
    plt.figure(figsize=(9, 5))
    plt.barh(top12["feature"], top12["mean_abs_shap"], color="#d95f02")
    plt.xlabel("Mean |SHAP Value| (Impact on Late Delivery Risk)")
    plt.title("Global Feature Importance — Delhi Cold-Chain Delay Predictor")
    plt.tight_layout()
    plt.savefig(SHAP_PLOT_PATH, dpi=150)
    plt.close()
    print(f"Saved global SHAP chart to {SHAP_PLOT_PATH}")

    # 8. Package & Save End-to-End Inference Pipeline + Threshold Config
    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", best_model),
        ]
    )
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_pipeline, MODEL_PATH, compress=3)

    config_payload = {
        "model_name": "Tuned LightGBM",
        "optimal_threshold": opt_thresh,
        "cost_matrix": {"fn_cost_inr": COST_FN, "fp_cost_inr": COST_FP},
        "test_metrics": {
            "baseline_pr_auc": round(baseline_test_pr_auc, 4),
            "tuned_pr_auc": round(tuned_test_pr_auc, 4),
            "relative_improvement_pct": round(pct_gain, 2),
            "tuned_roc_auc": round(float(roc_auc_score(y_test, tuned_test_probs)), 4),
            "precision_at_opt_thresh": round(float(precision_score(y_test, test_preds_opt)), 4),
            "recall_at_opt_thresh": round(float(recall_score(y_test, test_preds_opt)), 4),
            "f1_at_opt_thresh": round(float(f1_score(y_test, test_preds_opt)), 4),
            "test_cost_default_050_inr": test_cost_050,
            "test_cost_optimal_inr": test_cost_opt,
        },
        "validation_benchmark": val_results,
        "best_hyperparameters": search.best_params_,
        "feature_names": feature_names,
    }
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)

    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"\nSaved pipeline to {MODEL_PATH} ({size_mb:.2f} MB) and config to {CONFIG_PATH}")
    print(f"Total Stage 3 & 4 runtime: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()