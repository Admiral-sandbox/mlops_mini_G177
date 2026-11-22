import json

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# MP158 Rooftop Solar Energy Prediction — Exploratory Analysis & Pipeline Walkthrough\n",
            "\n",
            "**Group**: G177  \n",
            "**Course**: SCSE3040 MLOps  \n",
            "**Batch**: 47  \n",
            "**Target Variable**: `energy_kwh`  \n",
            "**Primary Metric**: Mean Absolute Error (MAE)\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": 1,
        "metadata": {},
        "outputs": [],
        "source": [
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "from mp158.data_validation import run_all_validation_checks\n",
            "from mp158.data_cleaning import clean_dataframe\n",
            "from mp158.drift_monitoring import calculate_psi\n",
            "\n",
            "# Load raw datasets\n",
            "df_train = pd.read_csv('../data/raw/train.csv')\n",
            "df_later = pd.read_csv('../data/raw/later.csv')\n",
            "df_holdout = pd.read_csv('../data/raw/holdout_features.csv')\n",
            "\n",
            "print(f\"train.csv shape: {df_train.shape}\")\n",
            "print(f\"later.csv shape: {df_later.shape}\")\n",
            "print(f\"holdout shape:   {df_holdout.shape}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Inspecting the Seven Data Quality Checks\n",
            "\n",
            "Let's programmatically execute all seven checks on `train.csv`:"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": 2,
        "metadata": {},
        "outputs": [],
        "source": [
            "findings = run_all_validation_checks()\n",
            "for issue, details in findings.items():\n",
            "    print(f\"{issue}: {details}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Visualizing Unit Mixup in Sunshine Hours by Area\n",
            "\n",
            "Notice how sunshine_hours in Old City is in minutes (~60x higher than Industrial and New Colony):"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": 3,
        "metadata": {},
        "outputs": [],
        "source": [
            "print(df_train.groupby('area')['sunshine_hours'].agg(['min', 'mean', 'median', 'max']))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Data Cleaning Pipeline\n",
            "\n",
            "Apply reproducible cleaning to remove duplicates, correct unit mixup, replace sentinels with NaN, and normalize roof types:"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": 4,
        "metadata": {},
        "outputs": [],
        "source": [
            "df_clean_train = clean_dataframe(df_train, is_train=True)\n",
            "print(f\"Cleaned train rows: {len(df_clean_train)}\")\n",
            "print(f\"Unique roof_types: {df_clean_train['roof_type'].unique()}\")\n",
            "print(df_clean_train.groupby('area')['sunshine_hours'].agg(['min', 'mean', 'max']))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Population Stability Index (PSI) Drift Monitoring\n",
            "\n",
            "Computing 10-bin PSI between cleaned `train.csv` and `later.csv`:"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": 5,
        "metadata": {},
        "outputs": [],
        "source": [
            "df_clean_later = clean_dataframe(df_later, is_train=False)\n",
            "num_cols = ['panel_area_m2', 'sunshine_hours', 'temp_c', 'dust_days', 'panel_age_yr', 'cloud_cover_pct']\n",
            "for col in num_cols:\n",
            "    psi_val = calculate_psi(df_clean_train[col], df_clean_later[col])\n",
            "    print(f\"Feature: {col:<18} | PSI: {psi_val:.4f}\")"
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "language_info": {
            "name": "python",
            "version": "3.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open("notebooks/exploration.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)
print("Saved notebooks/exploration.ipynb successfully")
