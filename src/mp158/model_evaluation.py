"""Model evaluation metrics and reporting utilities for MP158 Rooftop Solar Energy."""
from typing import Any, Dict
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_predictions(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> Dict[str, float]:
    """Calculate standard regression metrics: MAE, RMSE, MSE, R2."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mse": round(mse, 4),
        "r2": round(r2, 4),
    }


def evaluate_mae_by_group(
    df: pd.DataFrame,
    y_true_col: str,
    y_pred: np.ndarray,
    group_col: str = "area",
) -> Dict[str, float]:
    """Calculate MAE separately for each unique category in group_col."""
    df_eval = df.copy()
    df_eval["y_true"] = df_eval[y_true_col]
    df_eval["y_pred"] = y_pred
    df_eval["abs_err"] = (df_eval["y_true"] - df_eval["y_pred"]).abs()

    group_mae = {}
    for grp_val, grp_df in df_eval.groupby(group_col):
        group_mae[str(grp_val)] = round(float(grp_df["abs_err"].mean()), 4)

    return group_mae
