"""Pydantic schemas for MP158 Rooftop Solar Energy prediction service.
Enforces client validation rules on temp_c and sunshine_hours.
"""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """Prediction request schema with client business validation rules.
    
    Rules enforced via Field constraints and validators:
    1. temp_c > 75 is impossible and rejected with HTTP 422.
    2. sunshine_hours < 1 is always a typing mistake and rejected with HTTP 422.
    """

    panel_area_m2: float = Field(
        ...,
        gt=0.0,
        description="Total solar panel area in square metres (must be positive)",
        examples=[35.0],
    )
    sunshine_hours: float = Field(
        ...,
        ge=1.0,
        description="Hours of bright sunshine. Client rule: below 1 is rejected (ge=1.0).",
        examples=[7.5],
    )
    temp_c: float = Field(
        ...,
        le=75.0,
        description="Daily maximum temperature in Celsius. Client rule: above 75 is rejected (le=75.0).",
        examples=[32.5],
    )
    dust_days: float = Field(
        ...,
        ge=0.0,
        description="Days since panels were last cleaned (non-negative)",
        examples=[12.0],
    )
    panel_age_yr: float = Field(
        ...,
        ge=0.0,
        description="Age of panels in years (non-negative)",
        examples=[5.0],
    )
    cloud_cover_pct: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Cloud cover at noon in percent (0 to 100)",
        examples=[45.0],
    )
    roof_type: str = Field(
        ...,
        description="Roof type (sloped, flat, tin)",
        examples=["sloped"],
    )
    area: str = Field(
        ...,
        description="Part of city (Old City, New Colony, Industrial)",
        examples=["Industrial"],
    )

    model_config = ConfigDict(extra="forbid")


class PredictionResponse(BaseModel):
    """Standard prediction response schema."""

    prediction: float = Field(..., description="Predicted solar energy produced in kWh")
    unit: str = Field(default="kWh", description="Energy unit")


class HealthResponse(BaseModel):
    """Health status response schema."""

    status: str = Field(default="ok", description="Service health status")
