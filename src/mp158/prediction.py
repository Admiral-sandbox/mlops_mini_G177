"""Holdout prediction generator for MP158 Rooftop Solar Energy.
Loads production champion model, cleans and formats holdout features,
generates batch predictions, validates format, and saves to CSV.
"""
import logging
from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import numpy as np
import pandas as pd

from mp158.config import get_project_root, load_params
from mp158.data_cleaning import clean_dataframe

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_holdout_predictions(
    params: Optional[Dict[str, Any]] = None,
) -> Path:
    """Generate final predictions for holdout_features.csv using champion model.
    
    Validations:
    - Exactly 250 rows matching holdout_features.csv.
    - Exactly two columns: 'record_id,prediction'.
    - No NaN or infinite values.
    
    Returns:
        Path to generated predictions CSV file.
    """
    if params is None:
        params = load_params()

    root = get_project_root()
    holdout_path = root / params["paths"]["raw_holdout"]
    model_path = root / params["paths"]["model_path"]
    output_path = root / params["paths"]["holdout_predictions"]

    if not holdout_path.exists():
        raise FileNotFoundError(f"Holdout features not found at {holdout_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Champion model not found at {model_path}")

    logger.info(f"Loading holdout features from {holdout_path}...")
    df_raw_holdout = pd.read_csv(holdout_path)
    initial_rows = len(df_raw_holdout)

    # Clean holdout features with standard pipeline (is_train=False)
    df_clean_holdout = clean_dataframe(df_raw_holdout, params=params, is_train=False)

    # Load champion model
    logger.info(f"Loading champion model from {model_path}...")
    model = joblib.load(model_path)

    # Features
    feature_cols = (
        params["data"]["numerical_features"] + params["data"]["categorical_features"]
    )
    X_holdout = df_clean_holdout[feature_cols]

    # Predict
    logger.info("Generating predictions on holdout features...")
    predictions = model.predict(X_holdout)

    # Create submission dataframe
    df_preds = pd.DataFrame(
        {
            "record_id": df_raw_holdout["record_id"],
            "prediction": np.round(predictions, 4),
        }
    )

    # Comprehensive validation
    assert len(df_preds) == initial_rows, f"Expected {initial_rows} rows, got {len(df_preds)}"
    assert list(df_preds.columns) == ["record_id", "prediction"], f"Columns mismatch: {list(df_preds.columns)}"
    assert df_preds["record_id"].nunique() == initial_rows, "Duplicate record_id in predictions"
    assert not df_preds["prediction"].isnull().any(), "Found NaN in predictions"
    assert not np.isinf(df_preds["prediction"]).any(), "Found infinite values in predictions"

    # Save to predictions/holdout_predictions.csv
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_preds.to_csv(output_path, index=False)
    logger.info(f"Successfully generated {len(df_preds)} holdout predictions at {output_path}")

    return output_path


if __name__ == "__main__":
    generate_holdout_predictions()
