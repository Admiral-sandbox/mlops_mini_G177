"""Data drift monitoring and geographical performance monitoring for MP158.
Calculates 10-bin Population Stability Index (PSI) between reference train.csv
and newly arrived later.csv. Computes MAE by area to detect subgroup degradation.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

from mp158.config import get_project_root, load_params
from mp158.model_evaluation import evaluate_mae_by_group
from mp158.utils import load_yaml, save_yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def calculate_psi(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
    num_bins: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """Calculate the Population Stability Index (PSI) using exactly 10 bins.
    
    Formula:
    PSI = sum((actual_percentage - expected_percentage) * ln(actual_percentage / expected_percentage))
    
    Args:
        expected: Baseline distribution (from cleaned train.csv).
        actual: Monitored distribution (from later.csv).
        num_bins: Number of bins (default: 10).
        epsilon: Small positive value to prevent division by zero or log(0).
        
    Returns:
        PSI metric as float.
    """
    exp_series = pd.Series(expected).dropna()
    act_series = pd.Series(actual).dropna()

    # Derived 10 quantile bins from expected reference distribution
    percentiles = np.linspace(0, 100, num_bins + 1)
    bins = np.percentile(exp_series, percentiles)

    # If duplicate bins exist, fallback to equal-width bins
    if len(np.unique(bins)) < num_bins + 1:
        bins = np.linspace(exp_series.min(), exp_series.max(), num_bins + 1)

    bins[0] = -np.inf
    bins[-1] = np.inf

    exp_counts, _ = np.histogram(exp_series, bins=bins)
    act_counts, _ = np.histogram(act_series, bins=bins)

    exp_pct = exp_counts / len(exp_series)
    act_pct = act_counts / len(act_series)

    # Protect against 0 counts
    exp_pct = np.where(exp_pct == 0, epsilon, exp_pct)
    act_pct = np.where(act_pct == 0, epsilon, act_pct)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


def run_drift_monitoring(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute PSI calculation for all numeric features and MAE evaluation by area.
    
    Returns:
        Dictionary containing monitoring metrics and populates findings.yaml.
    """
    if params is None:
        params = load_params()

    root = get_project_root()
    train_clean_path = root / params["paths"]["processed_train"]
    later_clean_path = root / params["paths"]["processed_later"]
    model_path = root / params["paths"]["model_path"]

    df_train = pd.read_csv(train_clean_path)
    df_later = pd.read_csv(later_clean_path)
    v1_model = joblib.load(model_path)

    features_to_monitor = params["monitoring"]["numeric_features_to_monitor"]
    num_bins = params["monitoring"]["psi_bins"]
    epsilon = params["monitoring"]["epsilon"]

    logger.info("Computing PSI for numeric features...")
    psi_results = {}
    for feature in features_to_monitor:
        psi_val = calculate_psi(
            df_train[feature], df_later[feature], num_bins=num_bins, epsilon=epsilon
        )
        psi_results[feature] = round(psi_val, 4)
        logger.info(f"Feature: {feature} | PSI: {psi_val:.4f}")

    most_drifted = max(psi_results, key=psi_results.get)
    logger.info(
        f"Most drifted feature: {most_drifted} (PSI = {psi_results[most_drifted]:.4f})"
    )

    # Group-wise MAE on later.csv
    features = (
        params["data"]["numerical_features"] + params["data"]["categorical_features"]
    )
    X_later = df_later[features]
    y_later = df_later[params["data"]["target_col"]]

    y_pred_later = v1_model.predict(X_later)
    mae_by_group = evaluate_mae_by_group(
        df_later, params["data"]["target_col"], y_pred_later, group_col="area"
    )

    for grp, g_mae in mae_by_group.items():
        logger.info(f"Area: {grp} | MAE: {g_mae:.4f}")

    worst_group = max(mae_by_group, key=mae_by_group.get)
    logger.info(
        f"Worst-served group: {worst_group} (MAE = {mae_by_group[worst_group]:.4f})"
    )

    monitoring_report = {
        "psi": psi_results,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_group,
    }

    # Save drift report
    report_file = root / params["paths"]["reports_dir"] / "drift_report.json"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(monitoring_report, f, indent=2)
    logger.info(f"Saved drift report to {report_file}")

    # Update findings.yaml
    update_monitoring_findings(monitoring_report, params)

    return monitoring_report


def update_monitoring_findings(
    monitoring_report: Dict[str, Any], params: Dict[str, Any]
) -> None:
    """Update monitoring fields in findings.yaml."""
    root = get_project_root()
    findings_file = root / params["paths"]["findings_path"]
    root_findings = root / params["paths"]["root_findings_path"]

    for fpath in [findings_file, root_findings]:
        if fpath.exists():
            data = load_yaml(fpath)
            data["monitoring"]["psi"] = monitoring_report["psi"]
            data["monitoring"]["most_drifted_feature"] = monitoring_report[
                "most_drifted_feature"
            ]
            data["monitoring"]["mae_by_group"] = monitoring_report["mae_by_group"]
            data["monitoring"]["worst_served_group"] = monitoring_report[
                "worst_served_group"
            ]
            save_yaml(data, fpath)
            logger.info(f"Updated drift monitoring findings in {fpath}")


if __name__ == "__main__":
    run_drift_monitoring()
