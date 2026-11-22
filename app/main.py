"""Production FastAPI prediction service for MP158 Rooftop Solar Energy.
Provides /health and /predict endpoints with structured JSON logging to stdout.
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from app.logging_config import setup_json_logging
from app.schemas import HealthResponse, PredictionRequest, PredictionResponse
from mp158.data_cleaning import normalize_roof_type

logger = setup_json_logging()

# Global model container
model_artifact: Dict[str, Any] = {"pipeline": None, "version": "2"}


def get_model_path() -> Path:
    """Resolve model.joblib location."""
    current_dir = Path(__file__).resolve().parent
    # Check current or parent models/
    candidate1 = current_dir.parent / "models" / "model.joblib"
    candidate2 = current_dir / "models" / "model.joblib"
    candidate3 = Path("models/model.joblib")
    for cand in [candidate1, candidate2, candidate3]:
        if cand.exists():
            return cand
    return candidate1


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifact on startup."""
    model_path = get_model_path()
    try:
        model_artifact["pipeline"] = joblib.load(model_path)
        logger.info(
            {
                "event": "startup",
                "message": f"Successfully loaded champion model from {model_path}",
                "model_version": model_artifact["version"],
            }
        )
    except Exception as e:
        logger.error(
            {
                "event": "startup_error",
                "message": f"Failed to load model from {model_path}: {e}",
            }
        )
    yield


app = FastAPI(
    title="MP158 Rooftop Solar Energy Prediction Service",
    description="Production MLOps inference API for Jaipur Rooftop Solar Cooperative.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Health check endpoint",
)
def health_check() -> HealthResponse:
    """Return operational health status for readiness/liveness probes."""
    return HealthResponse(status="ok")


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate solar energy production prediction",
)
def predict(payload: PredictionRequest) -> PredictionResponse:
    """Predict energy_kwh from the exact 8 input features.
    
    Rejects temp_c > 75 and sunshine_hours < 1 with HTTP 422 before model invocation.
    """
    pipeline = model_artifact.get("pipeline")
    if pipeline is None:
        # Attempt fallback load
        model_path = get_model_path()
        if model_path.exists():
            pipeline = joblib.load(model_path)
            model_artifact["pipeline"] = pipeline
        else:
            logger.error({"event": "prediction_error", "status": "model_not_loaded"})
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Champion model artifact not loaded",
            )

    try:
        # Construct input DataFrame with exact 8 features
        input_data = {
            "panel_area_m2": [payload.panel_area_m2],
            "sunshine_hours": [payload.sunshine_hours],
            "temp_c": [payload.temp_c],
            "dust_days": [payload.dust_days],
            "panel_age_yr": [payload.panel_age_yr],
            "cloud_cover_pct": [payload.cloud_cover_pct],
            "roof_type": [normalize_roof_type(payload.roof_type)],
            "area": [payload.area],
        }
        df_input = pd.DataFrame(input_data)

        # Generate prediction
        raw_pred = pipeline.predict(df_input)
        pred_value = round(float(raw_pred[0]), 2)

        # Emit structured JSON log to stdout
        logger.info(
            {
                "event": "prediction",
                "model_version": model_artifact["version"],
                "prediction": pred_value,
                "status": "success",
            }
        )

        return PredictionResponse(prediction=pred_value, unit="kWh")

    except Exception as exc:
        logger.error(
            {
                "event": "prediction_error",
                "error": str(exc),
                "status": "failed",
            }
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {exc}",
        )
