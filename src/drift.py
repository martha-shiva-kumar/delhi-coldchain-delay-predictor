"""
Stage 5A: Data Drift Detection Module (PSI + Two-Sample KS Test).
Compares incoming batch feature distributions against training baseline (data/reference_stats.json).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

DRIFT_REF_PATH = Path("data/reference_stats.json")


def load_reference_stats(path: Path = DRIFT_REF_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_psi(expected_props: list[float], bin_edges: list[float | None], actual_values: np.ndarray) -> float:
    """Computes Population Stability Index (PSI) using training decile bin edges."""
    if len(actual_values) == 0:
        return 0.0

    last_idx = len(bin_edges) - 1
    edges = np.array(
        [
            (-np.inf if i == 0 else (np.inf if i == last_idx else float(e)))
            if e is None
            else float(e)
            for i, e in enumerate(bin_edges)
        ],
        dtype=np.float64,
    )
    actual_counts, _ = np.histogram(actual_values, bins=edges)
    actual_props = np.clip(actual_counts / max(actual_counts.sum(), 1), 1e-6, 1.0)
    exp_props = np.clip(np.asarray(expected_props, dtype=np.float64), 1e-6, 1.0)

    psi = np.sum((actual_props - exp_props) * np.log(actual_props / exp_props))
    return float(round(psi, 4))


def evaluate_batch_drift(clean_df: pd.DataFrame, ref_stats: dict) -> dict:
    """Evaluates numeric PSI + KS-test and categorical L1 shift across a batch of shipments."""
    feature_reports = {}
    max_psi = 0.0

    for col, stats in ref_stats["numeric"].items():
        if col not in clean_df.columns:
            continue
        actual = clean_df[col].dropna().to_numpy(dtype=np.float64)
        if len(actual) < 5:
            continue

        psi = compute_psi(stats["expected_props"], stats["bin_edges"], actual)
        ref_sample = np.asarray(ref_stats["sample_values"][col], dtype=np.float64)
        ks_stat, ks_pval = ks_2samp(ref_sample, actual)

        status = "STABLE"
        if psi >= 0.25:
            status = "SIGNIFICANT_DRIFT"
        elif psi >= 0.10:
            status = "MODERATE_DRIFT"

        max_psi = max(max_psi, psi)
        feature_reports[col] = {
            "psi": psi,
            "ks_statistic": round(float(ks_stat), 4),
            "ks_p_value": round(float(ks_pval), 4),
            "train_mean": round(float(stats["mean"]), 2),
            "batch_mean": round(float(actual.mean()), 2),
            "status": status,
        }

    for col, exp_shares in ref_stats["categorical"].items():
        if col not in clean_df.columns or len(clean_df) == 0:
            continue
        actual_shares = clean_df[col].astype(str).value_counts(normalize=True).to_dict()
        all_keys = set(exp_shares.keys()) | set(actual_shares.keys())
        max_shift = max(abs(actual_shares.get(k, 0.0) - exp_shares.get(k, 0.0)) for k in all_keys)
        feature_reports[col] = {
            "max_category_share_shift": round(float(max_shift), 4),
            "status": "SIGNIFICANT_DRIFT" if max_shift >= 0.15 else ("MODERATE_DRIFT" if max_shift >= 0.08 else "STABLE"),
        }

    overall_status = "STABLE"
    if max_psi >= 0.25:
        overall_status = "SIGNIFICANT_DRIFT"
    elif max_psi >= 0.10:
        overall_status = "MODERATE_DRIFT"

    return {
        "overall_status": overall_status,
        "max_numeric_psi": round(max_psi, 4),
        "batch_size": int(len(clean_df)),
        "features": feature_reports,
    }
