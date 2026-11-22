"""Tests for data cleaning pipeline using synthetic datasets."""
import numpy as np
import pandas as pd
import pytest

from mp158.data_cleaning import clean_dataframe, normalize_roof_type


@pytest.fixture
def synthetic_raw_data() -> pd.DataFrame:
    """Create synthetic messy DataFrame mimicking train.csv anomalies."""
    data = {
        "record_id": ["R001", "R002", "R003", "R004", "R001"],  # Row 0 and 4 are duplicates
        "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-01"],
        "panel_area_m2": [30.0, 40.0, 25.0, 50.0, 30.0],
        "sunshine_hours": [6.0, 480.0, 8.0, 5.0, 6.0],  # 480.0 is Old City unit mixup (minutes)
        "temp_c": [25.0, 28.0, 30.0, 22.0, 25.0],
        "dust_days": [10, 9999, 15, 5, 10],  # 9999 is sentinel
        "panel_age_yr": [3.0, 5.0, 7.0, 2.0, 3.0],
        "cloud_cover_pct": [40, 50, 30, 60, 40],
        "roof_type": ["sloped", "FLAT", "tin.", "slo.", "sloped"],  # Spelling variants
        "area": ["Industrial", "Old City", "New Colony", "Industrial", "Industrial"],
        "energy_kwh": [32.5, 34.0, 28.0, 41.0, 32.5],
    }
    return pd.DataFrame(data)


def test_duplicate_removal(synthetic_raw_data):
    """Verify that duplicate rows are detected and removed."""
    cleaned = clean_dataframe(synthetic_raw_data, is_train=True)
    assert len(cleaned) == 4, f"Expected 4 rows after dropping duplicates, got {len(cleaned)}"
    assert cleaned.duplicated().sum() == 0


def test_sentinel_replacement(synthetic_raw_data):
    """Verify that 9999 in dust_days is replaced by NaN."""
    cleaned = clean_dataframe(synthetic_raw_data, is_train=True)
    assert pd.isna(cleaned.loc[1, "dust_days"]), "Sentinel 9999 was not converted to NaN"
    assert (cleaned["dust_days"] == 9999).sum() == 0


def test_unit_mixup_correction(synthetic_raw_data):
    """Verify that sunshine_hours in Old City is divided by 60."""
    cleaned = clean_dataframe(synthetic_raw_data, is_train=True)
    # 480.0 minutes / 60 = 8.0 hours
    assert cleaned.loc[1, "sunshine_hours"] == 8.0, f"Expected 8.0, got {cleaned.loc[1, 'sunshine_hours']}"


def test_roof_type_normalization():
    """Verify spelling and casing normalization for roof_type."""
    variants = ["sloped", "SLOPED", "slo.", " Sloped ", "flat", "FLAT", "fla.", "tin", "TIN", "tin."]
    expected = ["sloped", "sloped", "sloped", "sloped", "flat", "flat", "flat", "tin", "tin", "tin"]
    for var, exp in zip(variants, expected):
        assert normalize_roof_type(var) == exp, f"Failed on '{var}': expected '{exp}', got '{normalize_roof_type(var)}'"
