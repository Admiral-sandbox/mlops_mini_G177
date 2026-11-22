"""Retraining pipeline for MP158 Rooftop Solar Energy.
Performs chronological retraining of v2 model combining cleaned train.csv and
first 70% of later.csv, evaluates v1 and v2 on untouched last 30% check split,
and applies the 12% promotion rule to update the champion model.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from mp158.config import get_project_root, load_params
from mp158.feature_engineering import build_full_pipeline
from mp158.mlflow_tracking import (
    log_experiment_run,
    register_and_promote_model,
    setup_mlflow,
)
from mp158.model_evaluation import evaluate_predictions
from mp158.model_training import prepare_data
from mp158.utils import load_yaml, save_yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def split_later_dataset(
    df_later: pd.DataFrame, train_ratio: float = 0.70
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sort later dataset by date and split chronologically into retrain and check sets."""
    df_sorted = df_later.sort_values("date").reset_index(drop=True)
    split_idx = int(len(df_sorted) * train_ratio)
    df_retrain = df_sorted.iloc[:split_idx].copy()
    df_check = df_sorted.iloc[split_idx:].copy()

    logger.info(
        f"Chronological later.csv split: Retrain (70%) = {len(df_retrain)} rows "
        f"({df_retrain['date'].min()} to {df_retrain['date'].max()}), "
        f"Check (30%) = {len(df_check)} rows ({df_check['date'].min()} to {df_check['date'].max()})"
    )
    return df_retrain, df_check


def run_retraining_pipeline(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute v2 model retraining and champion promotion evaluation.
    
    Returns:
        Dictionary with evaluation results and promotion decision.
    """
    if params is None:
        params = load_params()

    root = get_project_root()
    train_clean_path = root / params["paths"]["processed_train"]
    later_clean_path = root / params["paths"]["processed_later"]
    model_path = root / params["paths"]["model_path"]

    df_train = pd.read_csv(train_clean_path)
    df_later = pd.read_csv(later_clean_path)

    # Step 1 & 2: Chronological split of later.csv
    later_split_ratio = params["retraining"]["later_train_split"]
    later_retrain, later_check = split_later_dataset(df_later, train_ratio=later_split_ratio)

    X_check, y_check = prepare_data(later_check, params)

    # Step 3: Evaluate v1 on final 30% check dataset
    logger.info("Evaluating v1 model on the untouched 30% check dataset...")
    v1_model = joblib.load(model_path)
    y_pred_v1 = v1_model.predict(X_check)
    metrics_v1 = evaluate_predictions(y_check, y_pred_v1)
    mae_v1 = metrics_v1["mae"]
    logger.info(f"v1 MAE on check set: {mae_v1:.4f}")

    # Step 4: Combine train.csv + first 70% of later.csv
    df_combined = pd.concat([df_train, later_retrain], ignore_index=True)
    logger.info(f"Combined retrain dataset size: {len(df_combined)} rows")
    X_comb, y_comb = prepare_data(df_combined, params)

    # Step 5: Train v2 model
    logger.info("Training v2 model on combined dataset...")
    v2_pipeline = build_full_pipeline(LinearRegression(fit_intercept=True), params)
    v2_pipeline.fit(X_comb, y_comb)

    # Step 6: Evaluate v2 on exactly the same check set
    logger.info("Evaluating v2 model on the untouched 30% check dataset...")
    y_pred_v2 = v2_pipeline.predict(X_check)
    metrics_v2 = evaluate_predictions(y_check, y_pred_v2)
    mae_v2 = metrics_v2["mae"]
    logger.info(f"v2 MAE on check set: {mae_v2:.4f}")

    # Step 7: Promotion rule check (12% improvement required)
    improvement_pct = ((mae_v1 - mae_v2) / mae_v1) * 100.0
    multiplier = params["retraining"]["promotion_multiplier"]
    threshold_mae = mae_v1 * multiplier
    promote = mae_v2 <= threshold_mae

    decision = "promote" if promote else "keep"
    logger.info(
        f"Promotion Check: MAE_v1={mae_v1:.4f}, MAE_v2={mae_v2:.4f}, "
        f"Improvement={improvement_pct:.2f}%, Threshold={threshold_mae:.4f} | Decision: {decision}"
    )

    # Step 8: Log v2 to MLflow
    v2_run_id = log_experiment_run(
        model_name="v2_retrained_linear_regression",
        pipeline=v2_pipeline,
        hyperparameters={"fit_intercept": True, "training_rows": len(df_combined)},
        metrics={
            "mae": mae_v2,
            "mae_v1_on_check": mae_v1,
            "mae_v2_on_check": mae_v2,
            "improvement_pct": improvement_pct,
        },
        params=params,
        tags={"version": "v2", "decision": decision},
    )

    # Step 9: Model registry and promotion action
    champion_version = 1
    if promote:
        logger.info("Promoting v2 to Champion in MLflow Model Registry...")
        version_num = register_and_promote_model(
            model_name="MP158_Rooftop_Solar_v2",
            run_id=v2_run_id,
            version_alias="champion",
            registered_model_name=params["tracking"]["registered_model_name"],
            params=params,
        )
        champion_version = int(version_num)
        # Update production model artifact
        joblib.dump(v2_pipeline, model_path)
        logger.info(f"Updated production model at {model_path} to v2")
        
        # Reset best_run_id in findings.yaml to v1 best_run_id as required by findings.yaml comment
        root = get_project_root()
        comp_file = root / params["paths"]["reports_dir"] / "model_comparison.json"
        if comp_file.exists():
            with open(comp_file, "r", encoding="utf-8") as f:
                comp_data = json.load(f)
                v1_run_id = comp_data.get("best_run_id")
                if v1_run_id:
                    for fpath in [root / params["paths"]["findings_path"], root / params["paths"]["root_findings_path"]]:
                        if fpath.exists():
                            d = load_yaml(fpath)
                            d["tracking"]["best_run_id"] = v1_run_id
                            d["tracking"]["champion_version"] = champion_version
                            save_yaml(d, fpath)
    else:
        logger.info("Retaining v1 as champion. Registering v2 without promoting.")
        setup_mlflow(params)
        model_uri = f"runs:/{v2_run_id}/model"
        import mlflow
        reg_model = mlflow.register_model(
            model_uri=model_uri, name=params["tracking"]["registered_model_name"]
        )
        champion_version = "1"

    # Step 10: Update findings.yaml
    update_retraining_findings(
        mae_v1=mae_v1,
        mae_v2=mae_v2,
        decision=decision,
        champion_version=champion_version,
        params=params,
    )

    result = {
        "mae_v1_on_check": round(mae_v1, 4),
        "mae_v2_on_check": round(mae_v2, 4),
        "improvement_pct": round(improvement_pct, 2),
        "decision": decision,
        "champion_version": champion_version,
        "v2_run_id": v2_run_id,
    }
    return result


def update_retraining_findings(
    mae_v1: float,
    mae_v2: float,
    decision: str,
    champion_version: str,
    params: Dict[str, Any],
) -> None:
    """Update findings.yaml with retraining results and final decision."""
    root = get_project_root()
    findings_file = root / params["paths"]["findings_path"]
    root_findings = root / params["paths"]["root_findings_path"]

    for fpath in [findings_file, root_findings]:
        if fpath.exists():
            data = load_yaml(fpath)
            data["monitoring"]["mae_v1_on_check"] = round(float(mae_v1), 4)
            data["monitoring"]["mae_v2_on_check"] = round(float(mae_v2), 4)
            data["monitoring"]["decision"] = decision
            data["tracking"]["champion_version"] = champion_version
            save_yaml(data, fpath)
            logger.info(f"Updated retraining findings in {fpath}")


if __name__ == "__main__":
    run_retraining_pipeline()
