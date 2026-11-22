"""Tests for data validation checks using synthetic data."""
import pandas as pd
import pytest

from mp158.data_validation import (
    check_duplicate_rows,
    check_leaking_column,
    check_sentinel_value,
    check_spelling_variants,
    check_unit_mixup,
)


def test_validation_sentinel():
    """Verify sentinel detection on synthetic data."""
    df = pd.DataFrame({"dust_days": [1, 2, 9999, 4, 9999], "val": [10, 20, 30, 40, 50]})
    res = check_sentinel_value(df, candidates=(-1, -999, 999, 9999))
    assert res["present"] is True
    assert res["column"] == "dust_days"
    assert res["value"] == 9999
    assert res["count"] == 2


def test_validation_duplicates():
    """Verify duplicate detection on synthetic data."""
    df = pd.DataFrame({"a": [1, 2, 1], "b": [3, 4, 3]})
    res = check_duplicate_rows(df)
    assert res["present"] is True
    assert res["count"] == 1


def test_validation_unit_mixup():
    """Verify unit mixup detection."""
    df = pd.DataFrame(
        {
            "area": ["Industrial"] * 10 + ["Old City"] * 10,
            "sunshine_hours": [6.0] * 10 + [360.0] * 10,  # 60x difference
            "temp_c": [25.0] * 20,
            "dust_days": [10] * 20,
            "panel_area_m2": [30.0] * 20,
            "panel_age_yr": [5.0] * 20,
            "cloud_cover_pct": [50] * 20,
        }
    )
    res = check_unit_mixup(df, group_col="area")
    assert res["present"] is True
    assert res["column"] == "sunshine_hours"
    assert res["group_value"] == "Old City"
    assert res["factor"] == 60.0


def test_validation_leakage():
    """Verify leakage detection when training has extra columns missing from holdout."""
    df_train = pd.DataFrame({"f1": [1, 2], "f2": [3, 4], "post_meter_reading": [100, 200], "energy_kwh": [10, 20]})
    df_holdout = pd.DataFrame({"f1": [1, 2], "f2": [3, 4]})
    res = check_leaking_column(df_train, df_holdout, target_col="energy_kwh")
    assert res["present"] is True
    assert res["column"] == "post_meter_reading"
