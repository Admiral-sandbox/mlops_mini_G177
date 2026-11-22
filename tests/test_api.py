"""API integration tests using FastAPI TestClient."""
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    """Verify that GET /health returns status 200 and {'status': 'ok'}."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data == {"status": "ok"}


def test_predict_valid_request():
    """Verify POST /predict returns 200, numeric prediction, and unit 'kWh'."""
    payload = {
        "panel_area_m2": 35.0,
        "sunshine_hours": 7.5,
        "temp_c": 30.0,
        "dust_days": 10.0,
        "panel_age_yr": 4.5,
        "cloud_cover_pct": 40.0,
        "roof_type": "sloped",
        "area": "Industrial",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], (int, float))
    assert data["unit"] == "kWh"


def test_predict_temp_above_75_rejected():
    """Verify client rule: temp_c > 75 is rejected with HTTP 422."""
    payload = {
        "panel_area_m2": 35.0,
        "sunshine_hours": 7.5,
        "temp_c": 76.0,  # Invalid: > 75
        "dust_days": 10.0,
        "panel_age_yr": 4.5,
        "cloud_cover_pct": 40.0,
        "roof_type": "sloped",
        "area": "Industrial",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_sunshine_below_1_rejected():
    """Verify client rule: sunshine_hours < 1 is rejected with HTTP 422."""
    payload = {
        "panel_area_m2": 35.0,
        "sunshine_hours": 0.8,  # Invalid: < 1.0
        "temp_c": 30.0,
        "dust_days": 10.0,
        "panel_age_yr": 4.5,
        "cloud_cover_pct": 40.0,
        "roof_type": "sloped",
        "area": "Industrial",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_missing_field_rejected():
    """Verify that a request missing required fields returns HTTP 422."""
    payload = {
        "panel_area_m2": 35.0,
        "sunshine_hours": 7.5,
        # missing temp_c
        "dust_days": 10.0,
        "panel_age_yr": 4.5,
        "cloud_cover_pct": 40.0,
        "roof_type": "sloped",
        "area": "Industrial",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_extra_field_rejected():
    """Verify that unknown/extra fields (like record_id or energy_kwh) are rejected."""
    payload = {
        "panel_area_m2": 35.0,
        "sunshine_hours": 7.5,
        "temp_c": 30.0,
        "dust_days": 10.0,
        "panel_age_yr": 4.5,
        "cloud_cover_pct": 40.0,
        "roof_type": "sloped",
        "area": "Industrial",
        "record_id": "R9999",  # Extra forbidden field
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
