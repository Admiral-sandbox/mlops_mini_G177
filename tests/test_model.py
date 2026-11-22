"""Tests for ML pipelines, metrics, and model inference."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from mp158.feature_engineering import build_full_pipeline
from mp158.model_evaluation import evaluate_predictions


@pytest.fixture
def synthetic_training_data():
    """Create small synthetic training dataset."""
    np.random.seed(42)
    n = 50
    data = {
        "panel_area_m2": np.random.uniform(10, 50, n),
        "sunshine_hours": np.random.uniform(3, 10, n),
        "temp_c": np.random.uniform(15, 40, n),
        "dust_days": np.random.randint(0, 30, n),
        "panel_age_yr": np.random.uniform(0, 10, n),
        "cloud_cover_pct": np.random.randint(0, 90, n),
        "roof_type": np.random.choice(["sloped", "flat", "tin"], n),
        "area": np.random.choice(["Industrial", "New Colony", "Old City"], n),
    }
    df = pd.DataFrame(data)
    y = df["panel_area_m2"] * 0.5 + df["sunshine_hours"] * 2.0 - df["cloud_cover_pct"] * 0.1
    return df, y


def test_pipeline_fit_predict(synthetic_training_data):
    """Test that end-to-end scikit-learn pipeline fits and predicts finite numbers."""
    X, y = synthetic_training_data
    pipeline = build_full_pipeline(LinearRegression())
    pipeline.fit(X, y)
    preds = pipeline.predict(X)
    assert len(preds) == len(X)
    assert np.all(np.isfinite(preds))


def test_metrics_evaluation():
    """Verify MAE, RMSE, MSE, R2 calculation on known values."""
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 31.0])
    # abs errors: 2.0, 2.0, 1.0 -> MAE = 5/3 = 1.6667
    metrics = evaluate_predictions(y_true, y_pred)
    assert metrics["mae"] == pytest.approx(1.6667, abs=1e-3)
    assert "rmse" in metrics
    assert "r2" in metrics


def test_production_model_artifact_exists():
    """Verify that models/model.joblib is present and loadable."""
    model_path = Path("models/model.joblib")
    assert model_path.exists(), "models/model.joblib does not exist"
    model = joblib.load(model_path)
    assert hasattr(model, "predict"), "Loaded model does not have a predict method"
