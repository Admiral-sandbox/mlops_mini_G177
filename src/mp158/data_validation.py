"""Data validation module for MP158 Rooftop Solar Energy.
Performs programmatic discovery of the seven potential data quality problems
on train.csv and compares with holdout_features.csv / later.csv.
"""
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import yaml

from mp158.config import get_project_root, load_params
from mp158.utils import load_yaml, save_yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def check_leaking_column(
    df_train: pd.DataFrame, df_holdout: pd.DataFrame, target_col: str = "energy_kwh"
) -> Dict[str, Any]:
    """Check for data leakage: columns present in train but missing from holdout
    or features showing post-event correlation with target.
    """
    logger.info("Investigating Check 1: Leaking Column...")
    train_cols = set(df_train.columns)
    holdout_cols = set(df_holdout.columns)
    diff = train_cols - holdout_cols - {target_col}

    leaking_col = None
    present = False

    if diff:
        # Columns present in train but absent in holdout are potential leakage
        leaking_col = list(diff)[0]
        present = True
        logger.warning(f"Found column in train missing from holdout: {leaking_col}")
    else:
        # Also check for near-perfect correlation (> 0.99)
        num_cols = df_train.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if col != target_col:
                corr = abs(df_train[col].corr(df_train[target_col]))
                if corr > 0.98:
                    leaking_col = col
                    present = True
                    logger.warning(f"Found near-perfect correlation ({corr:.4f}) in {col}")
                    break

    result = {
        "present": bool(present),
        "column": leaking_col if present else None,
    }
    logger.info(f"Check 1 Result: {result}")
    return result


def check_unit_mixup(
    df_train: pd.DataFrame, group_col: str = "area"
) -> Dict[str, Any]:
    """Check for numerical columns recorded in different units across areas."""
    logger.info("Investigating Check 2: Unit Mixup...")
    num_cols = [
        "panel_area_m2",
        "sunshine_hours",
        "temp_c",
        "dust_days",
        "panel_age_yr",
        "cloud_cover_pct",
    ]

    unit_mixup_found = False
    affected_col = None
    affected_group = None
    exact_factor = None

    for col in num_cols:
        group_means = df_train.groupby(group_col)[col].mean()
        group_medians = df_train.groupby(group_col)[col].median()
        
        # Check ratio of max group mean to min group mean
        max_group = group_means.idxmax()
        min_group = group_means.idxmin()
        ratio = group_means[max_group] / (group_means[min_group] + 1e-6)

        # Standard conversion factors: 10, 12, 60, 100, 1000
        for factor_candidate in [10.0, 12.0, 60.0, 100.0, 1000.0]:
            if 0.85 * factor_candidate <= ratio <= 1.15 * factor_candidate:
                # Confirmed unit mixup
                unit_mixup_found = True
                affected_col = col
                affected_group = str(max_group)
                exact_factor = float(factor_candidate)
                logger.warning(
                    f"Unit mixup detected in '{col}' for area '{affected_group}'. "
                    f"Ratio: {ratio:.2f}, Exact factor: {exact_factor}"
                )
                break
        if unit_mixup_found:
            break

    result = {
        "present": bool(unit_mixup_found),
        "column": affected_col if unit_mixup_found else None,
        "group_value": affected_group if unit_mixup_found else None,
        "factor": exact_factor if unit_mixup_found else None,
    }
    logger.info(f"Check 2 Result: {result}")
    return result


def check_sentinel_value(
    df_train: pd.DataFrame, candidates=(-1, -999, 999, 9999)
) -> Dict[str, Any]:
    """Check for sentinel values in numerical columns."""
    logger.info("Investigating Check 3: Sentinel Values...")
    num_cols = df_train.select_dtypes(include=[np.number]).columns

    found_sentinel = False
    found_col = None
    found_val = None
    occurrence_count = 0

    for col in num_cols:
        for val in candidates:
            cnt = int((df_train[col] == val).sum())
            if cnt > 0:
                found_sentinel = True
                found_col = col
                found_val = val
                occurrence_count = cnt
                logger.warning(
                    f"Found sentinel {val} in column '{col}' with {cnt} occurrences"
                )
                break
        if found_sentinel:
            break

    result = {
        "present": bool(found_sentinel),
        "column": found_col if found_sentinel else None,
        "value": found_val if found_sentinel else None,
        "count": occurrence_count if found_sentinel else None,
    }
    logger.info(f"Check 3 Result: {result}")
    return result


def check_duplicate_rows(df_train: pd.DataFrame) -> Dict[str, Any]:
    """Check for duplicate rows in training data."""
    logger.info("Investigating Check 4: Duplicate Rows...")
    dup_count = int(df_train.duplicated().sum())
    present = dup_count > 0
    if present:
        logger.warning(f"Detected {dup_count} duplicate rows in train.csv")

    result = {
        "present": bool(present),
        "count": dup_count if present else None,
    }
    logger.info(f"Check 4 Result: {result}")
    return result


def check_stuck_sensor(
    df_train: pd.DataFrame, min_consecutive_days: int = 5
) -> Dict[str, Any]:
    """Check for stuck sensor readings that remain constant for extended days."""
    logger.info("Investigating Check 5: Stuck Sensor...")
    df_sorted = df_train.sort_values("date").copy()
    sensor_cols = [
        "sunshine_hours",
        "temp_c",
        "dust_days",
        "panel_age_yr",
        "cloud_cover_pct",
    ]

    stuck_found = False
    stuck_col = None
    start_date = None
    end_date = None

    for col in sensor_cols:
        daily = df_sorted.groupby("date")[col].agg(["nunique", "min", "max"])
        # Check if on every day in a streak, all records had the exact same constant reading
        constant_days = daily[daily["nunique"] == 1].copy()
        if len(constant_days) >= min_consecutive_days:
            # Check for consecutive date runs
            dates = pd.to_datetime(constant_days.index)
            date_diff = (dates.to_series().diff().dt.days != 1).cumsum()
            for _, grp in dates.to_series().groupby(date_diff):
                if len(grp) >= min_consecutive_days:
                    # Verify value is constant across those days
                    vals = [
                        df_sorted[df_sorted["date"] == str(d.date())][col].iloc[0]
                        for d in grp
                    ]
                    if len(set(vals)) == 1:
                        stuck_found = True
                        stuck_col = col
                        start_date = str(grp.iloc[0].date())
                        end_date = str(grp.iloc[-1].date())
                        logger.warning(
                            f"Stuck sensor found in '{col}' from {start_date} to {end_date}"
                        )
                        break
        if stuck_found:
            break

    result = {
        "present": bool(stuck_found),
        "column": stuck_col if stuck_found else None,
        "start_date": start_date if stuck_found else None,
        "end_date": end_date if stuck_found else None,
    }
    logger.info(f"Check 5 Result: {result}")
    return result


def check_target_typos(
    df_train: pd.DataFrame, target_col: str = "energy_kwh", factor_typo: float = 10.0
) -> Dict[str, Any]:
    """Check for target typos entered an order of magnitude (10x) too large."""
    logger.info("Investigating Check 6: Target Typos...")
    targets = df_train[target_col].dropna().sort_values()
    q75 = targets.quantile(0.75)
    median = targets.median()

    # If typos exist, they sit far above normal max, typically > 3 * q75 or > 100 kWh
    threshold = max(q75 * 3, median * 5)
    typos = df_train[df_train[target_col] > threshold]
    typo_count = int(len(typos))
    present = typo_count > 0

    if present:
        logger.warning(
            f"Detected {typo_count} target typos with values > {threshold:.2f}"
        )

    result = {
        "present": bool(present),
        "count": typo_count if present else None,
    }
    logger.info(f"Check 6 Result: {result}")
    return result


def check_spelling_variants(
    df_train: pd.DataFrame, df_later: pd.DataFrame
) -> Dict[str, Any]:
    """Check for spelling/casing variations in categorical columns."""
    logger.info("Investigating Check 7: Spelling Variants...")
    cat_cols = ["roof_type", "area"]

    variant_found = False
    affected_col = None
    true_levels = None

    for col in cat_cols:
        train_levels = df_train[col].nunique()
        later_levels = df_later[col].nunique()

        # If train has significantly more unique levels than later.csv
        # or contains punctuation/casing variants
        normalized_train = (
            df_train[col]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace(".", "", regex=False)
        )
        cleaned_levels = normalized_train.nunique()

        if train_levels > later_levels or train_levels > cleaned_levels:
            variant_found = True
            affected_col = col
            true_levels = int(later_levels)
            logger.warning(
                f"Spelling variants in '{col}': {train_levels} raw levels vs {true_levels} true levels"
            )
            break

    result = {
        "present": bool(variant_found),
        "column": affected_col if variant_found else None,
        "true_levels": true_levels if variant_found else None,
    }
    logger.info(f"Check 7 Result: {result}")
    return result


def run_all_validation_checks(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute all seven programmatic data quality checks and return findings dict."""
    if params is None:
        params = load_params()

    root = get_project_root()
    raw_train_path = root / params["paths"]["raw_train"]
    raw_later_path = root / params["paths"]["raw_later"]
    raw_holdout_path = root / params["paths"]["raw_holdout"]

    df_train = pd.read_csv(raw_train_path)
    df_later = pd.read_csv(raw_later_path)
    df_holdout = pd.read_csv(raw_holdout_path)

    findings = {
        "leaking_column": check_leaking_column(df_train, df_holdout),
        "unit_mixup": check_unit_mixup(df_train),
        "sentinel_value": check_sentinel_value(df_train),
        "duplicate_rows": check_duplicate_rows(df_train),
        "stuck_sensor": check_stuck_sensor(df_train),
        "target_typos": check_target_typos(df_train),
        "spelling_variants": check_spelling_variants(df_train, df_later),
    }

    # Save findings to JSON report
    report_path = root / params["paths"]["reports_dir"] / "data_quality_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(findings, f, indent=2)
    logger.info(f"Saved data quality report to {report_path}")

    # Update findings.yaml
    update_findings_yaml(findings, params)

    return findings


def update_findings_yaml(findings: Dict[str, Any], params: Dict[str, Any]) -> None:
    """Update findings.yaml with validated findings while strictly preserving structure."""
    root = get_project_root()
    findings_file = root / params["paths"]["findings_path"]
    
    # Read existing findings.yaml
    if findings_file.exists():
        data = load_yaml(findings_file)
    else:
        root_findings = root / params["paths"]["root_findings_path"]
        data = load_yaml(root_findings)

    # Ensure metadata
    data["group_id"] = params["project"]["group_id"]
    data["problem_id"] = params["project"]["id"]

    # Update data_issues
    for key, val in findings.items():
        data["data_issues"][key] = val

    # Save to reports/findings.yaml
    save_yaml(data, findings_file)
    # Also synchronize root findings.yaml
    root_findings = root / params["paths"]["root_findings_path"]
    save_yaml(data, root_findings)
    logger.info(f"Successfully updated {findings_file} and {root_findings}")


if __name__ == "__main__":
    run_all_validation_checks()
