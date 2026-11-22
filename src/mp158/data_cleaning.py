"""Data cleaning pipeline for MP158 Rooftop Solar Energy.
Provides reproducible cleaning of raw datasets according to verified findings.
"""
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd

from mp158.config import get_project_root, load_params

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def normalize_roof_type(val: Any) -> str:
    """Normalize roof_type spelling, casing, and trailing dots to canonical categories."""
    if pd.isna(val):
        return "sloped"  # default fallback
    s = str(val).strip().lower().rstrip(".")
    if "slop" in s or s == "slo":
        return "sloped"
    elif "flat" in s or s == "fla":
        return "flat"
    elif "tin" in s:
        return "tin"
    return s


def clean_dataframe(
    df_raw: pd.DataFrame,
    params: Optional[Dict[str, Any]] = None,
    is_train: bool = True,
) -> pd.DataFrame:
    """Clean a raw dataset according to verified data quality findings.
    
    Cleaning steps:
    1. Drop duplicate rows (in training).
    2. Convert sentinel values (9999 in dust_days) to NaN for proper imputation.
    3. Fix unit mixup (divide sunshine_hours in Old City by 60).
    4. Normalize spelling variants in roof_type to canonical ('sloped', 'flat', 'tin').
    5. Convert date column to ISO date format string.
    6. Validate feature ranges.
    
    Args:
        df_raw: Raw DataFrame.
        params: Configuration dictionary.
        is_train: Whether this is training data.
        
    Returns:
        Cleaned DataFrame.
    """
    if params is None:
        params = load_params()

    df = df_raw.copy()

    # Step 1: Drop duplicate records
    if is_train and params["data"]["cleaning"]["drop_duplicates"]:
        initial_len = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        dropped = initial_len - len(df)
        logger.info(f"Dropped {dropped} duplicate rows (from {initial_len} to {len(df)})")

    # Step 2: Handle sentinel values in dust_days
    sentinel = params["data"]["cleaning"]["sentinel_values"].get("dust_days", 9999)
    if "dust_days" in df.columns:
        sentinel_count = (df["dust_days"] == sentinel).sum()
        if sentinel_count > 0:
            logger.info(f"Replacing {sentinel_count} sentinel ({sentinel}) values in dust_days with NaN")
            df["dust_days"] = df["dust_days"].replace(sentinel, np.nan)

    # Step 3: Fix unit mixup in sunshine_hours for Old City
    mixup_cfg = params["data"]["cleaning"]["unit_mixup"]
    mix_col = mixup_cfg["column"]
    group_col = mixup_cfg["group_col"]
    group_val = mixup_cfg["group_val"]
    factor = float(mixup_cfg["factor"])

    if mix_col in df.columns and group_col in df.columns:
        mask = (df[group_col] == group_val) & (df[mix_col] > 24.0)  # entries in minutes
        affected_count = mask.sum()
        if affected_count > 0:
            logger.info(
                f"Fixing unit mixup: dividing {affected_count} rows of '{mix_col}' "
                f"in '{group_val}' by {factor}"
            )
            df.loc[mask, mix_col] = df.loc[mask, mix_col] / factor

    # Step 4: Normalize spelling variants in roof_type
    if "roof_type" in df.columns:
        raw_uniques = df["roof_type"].nunique()
        df["roof_type"] = df["roof_type"].apply(normalize_roof_type)
        logger.info(
            f"Normalized roof_type from {raw_uniques} raw variants to "
            f"{df['roof_type'].nunique()} canonical levels: {list(df['roof_type'].unique())}"
        )

    # Step 5: Parse date
    date_col = params["data"]["date_col"]
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")

    # Step 6: Validate feature ranges
    if "temp_c" in df.columns:
        invalid_temp = (df["temp_c"] < -10) | (df["temp_c"] > 75)
        if invalid_temp.sum() > 0:
            logger.warning(f"Found {invalid_temp.sum()} invalid temp_c readings")
            
    if "sunshine_hours" in df.columns:
        invalid_sun = df["sunshine_hours"] < 0
        if invalid_sun.sum() > 0:
            logger.warning(f"Found {invalid_sun.sum()} negative sunshine_hours readings")

    return df


def clean_and_save_datasets(params: Optional[Dict[str, Any]] = None) -> Tuple[Path, Path]:
    """Clean both train.csv and later.csv and save to data/processed/."""
    if params is None:
        params = load_params()

    root = get_project_root()
    raw_train_path = root / params["paths"]["raw_train"]
    raw_later_path = root / params["paths"]["raw_later"]

    out_train_path = root / params["paths"]["processed_train"]
    out_later_path = root / params["paths"]["processed_later"]

    out_train_path.parent.mkdir(parents=True, exist_ok=True)

    # Process train
    df_raw_train = pd.read_csv(raw_train_path)
    df_clean_train = clean_dataframe(df_raw_train, params=params, is_train=True)
    df_clean_train.to_csv(out_train_path, index=False)
    logger.info(f"Saved cleaned train dataset ({len(df_clean_train)} rows) to {out_train_path}")

    # Process later
    df_raw_later = pd.read_csv(raw_later_path)
    df_clean_later = clean_dataframe(df_raw_later, params=params, is_train=False)
    df_clean_later.to_csv(out_later_path, index=False)
    logger.info(f"Saved cleaned later dataset ({len(df_clean_later)} rows) to {out_later_path}")

    return out_train_path, out_later_path


if __name__ == "__main__":
    clean_and_save_datasets()
