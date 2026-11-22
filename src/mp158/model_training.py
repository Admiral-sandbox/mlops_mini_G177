"""Model training pipeline for MP158 Rooftop Solar Energy.
Trains candidate regressors using scikit-learn pipelines with time-ordered split,
tracks experiments via MLflow, registers champion model, and serializes artifact.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression

from mp158.config import get_project_root, load_params
from mp158.feature_engineering import build_full_pipeline
from mp158.mlflow_tracking import log_experiment_run, register_and_promote_model, setup_mlflow
from mp158.model_evaluation import evaluate_predictions

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def prepare_data(
    df: pd.DataFrame, params: Optional[Dict[str, Any]] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X and target series y."""
    if params is None:
        params = load_params()

    target_col = params["data"]["target_col"]
    feature_cols = (
        params["data"]["numerical_features"] + params["data"]["categorical_features"]
    )

    X = df[feature_cols].copy()
    y = df[target_col].copy()
    return X, y


def time_series_train_val_split(
    df: pd.DataFrame, val_size: float = 0.20
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset chronologically based on date column to prevent future leakage."""
    df_sorted = df.sort_values("date").reset_index(drop=True)
    split_idx = int(len(df_sorted) * (1.0 - val_size))
    train_df = df_sorted.iloc[:split_idx].copy()
    val_df = df_sorted.iloc[split_idx:].copy()
    logger.info(
        f"Chronological split: Train = {len(train_df)} rows ({train_df['date'].min()} to {train_df['date'].max()}), "
        f"Val = {len(val_df)} rows ({val_df['date'].min()} to {val_df['date'].max()})"
    )
    return train_df, val_df


def train_v1_models(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Train multiple candidate models on cleaned train data, log to MLflow,
    select best model by MAE, and register as champion.
    """
    if params is None:
        params = load_params()

    root = get_project_root()
    train_clean_path = root / params["paths"]["processed_train"]
    if not train_clean_path.exists():
        raise FileNotFoundError(
            f"Cleaned training data not found at {train_clean_path}. Run data_cleaning first."
        )

    df_train = pd.read_csv(train_clean_path)
    train_df, val_df = time_series_train_val_split(
        df_train, val_size=params["training"]["val_size"]
    )

    X_train, y_train = prepare_data(train_df, params)
    X_val, y_val = prepare_data(val_df, params)

    models_cfg = params["training"]["models"]

    # Define candidate models
    candidates = {
        "linear_regression": (
            LinearRegression(
                fit_intercept=models_cfg["linear_regression"].get("fit_intercept", True)
            ),
            models_cfg["linear_regression"],
        ),
        "random_forest": (
            RandomForestRegressor(
                n_estimators=models_cfg["random_forest"]["n_estimators"],
                max_depth=models_cfg["random_forest"]["max_depth"],
                min_samples_split=models_cfg["random_forest"]["min_samples_split"],
                random_state=models_cfg["random_forest"]["random_state"],
            ),
            models_cfg["random_forest"],
        ),
        "gradient_boosting": (
            GradientBoostingRegressor(
                n_estimators=models_cfg["gradient_boosting"]["n_estimators"],
                learning_rate=models_cfg["gradient_boosting"]["learning_rate"],
                max_depth=models_cfg["gradient_boosting"]["max_depth"],
                min_samples_split=models_cfg["gradient_boosting"]["min_samples_split"],
                random_state=models_cfg["gradient_boosting"]["random_state"],
            ),
            models_cfg["gradient_boosting"],
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingRegressor(
                max_iter=models_cfg["hist_gradient_boosting"]["max_iter"],
                learning_rate=models_cfg["hist_gradient_boosting"]["learning_rate"],
                max_depth=models_cfg["hist_gradient_boosting"]["max_depth"],
                random_state=models_cfg["hist_gradient_boosting"]["random_state"],
            ),
            models_cfg["hist_gradient_boosting"],
        ),
    }

    results = {}
    best_model_name = None
    best_mae = float("inf")
    best_pipeline = None
    best_run_id = None

    for m_name, (model_obj, hparams) in candidates.items():
        logger.info(f"Training candidate model: {m_name}...")
        pipeline = build_full_pipeline(model_obj, params)
        pipeline.fit(X_train, y_train)

        # Evaluate on validation
        y_val_pred = pipeline.predict(X_val)
        val_metrics = evaluate_predictions(y_val, y_val_pred)

        # Evaluate on train
        y_train_pred = pipeline.predict(X_train)
        train_metrics = evaluate_predictions(y_train, y_train_pred)

        metrics_to_log = {
            "val_mae": val_metrics["mae"],
            "mae": val_metrics["mae"],  # handbook requires a metric containing 'mae'
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
            "train_mae": train_metrics["mae"],
        }

        # Log to MLflow
        run_id = log_experiment_run(
            model_name=m_name,
            pipeline=pipeline,
            hyperparameters=hparams,
            metrics=metrics_to_log,
            params=params,
            tags={"validation_strategy": "time_series_split", "version": "v1"},
        )

        results[m_name] = {
            "run_id": run_id,
            "val_metrics": val_metrics,
            "train_metrics": train_metrics,
            "hyperparameters": hparams,
        }

        logger.info(f"Model: {m_name} | Val MAE: {val_metrics['mae']:.4f} | R2: {val_metrics['r2']:.4f}")

        if val_metrics["mae"] < best_mae:
            best_mae = val_metrics["mae"]
            best_model_name = m_name
            best_pipeline = pipeline
            best_run_id = run_id

    logger.info(
        f"Selected Best Model: {best_model_name} with Validation MAE: {best_mae:.4f}"
    )

    # Re-train best pipeline on full 1000 cleaned training records
    logger.info("Fitting best pipeline on full cleaned training dataset (v1)...")
    X_full, y_full = prepare_data(df_train, params)
    best_pipeline.fit(X_full, y_full)

    # Save to models/model.joblib
    model_save_path = root / params["paths"]["model_path"]
    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_save_path)
    logger.info(f"Saved champion model artifact to {model_save_path}")

    # Register best model in MLflow Model Registry as v1 and assign champion alias
    champion_ver = register_and_promote_model(
        model_name=best_model_name,
        run_id=best_run_id,
        version_alias="champion",
        params=params,
    )

    # Save model comparison report
    comparison_report = {
        "validation_strategy": "Chronological Time-Series Split (80% Train, 20% Val)",
        "best_model": best_model_name,
        "best_val_mae": best_mae,
        "best_run_id": best_run_id,
        "champion_version": champion_ver,
        "candidate_models": results,
    }
    comp_file = root / params["paths"]["reports_dir"] / "model_comparison.json"
    comp_file.parent.mkdir(parents=True, exist_ok=True)
    with open(comp_file, "w", encoding="utf-8") as f:
        json.dump(comparison_report, f, indent=2)
    logger.info(f"Saved model comparison report to {comp_file}")

    return comparison_report


if __name__ == "__main__":
    train_v1_models()
