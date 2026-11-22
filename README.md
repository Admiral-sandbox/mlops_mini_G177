# MP158 — Rooftop Solar Energy Prediction (Jaipur)

[![CI Pipeline](https://github.com/G177/MP158-Rooftop-Solar-MLOps/actions/workflows/ci.yml/badge.svg)](https://github.com/G177/MP158-Rooftop-Solar-MLOps/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![DVC Tracked](https://img.shields.io/badge/data-DVC%20tracked-9cf.svg)](https://dvc.org)
[![MLflow Tracking](https://img.shields.io/badge/experiments-MLflow-0194E2.svg)](https://mlflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-mp158--api%3A1.0-2496ED.svg)](https://www.docker.com)
[![License: Academic](https://img.shields.io/badge/Course-SCSE3040%20MLOps-orange.svg)](#)

---

## 1. Project Information & Group Details

- **Course**: SCSE3040 MLOps
- **Project ID**: `MP158`
- **Project Name**: Rooftop Solar Energy Prediction — Jaipur
- **Group ID**: `G177`
- **Batch**: 47
- **Faculty Mentor**: Richa Sharma

### Group Members & Enrolment Numbers

| S.No. | Enrolment No. | Student Name | Assigned Role | Primary Module Ownership |
| :---: | :---: | :---: | :---: | :---: |
| 1 | `S24CSEU1769` | **Alisha** | Data Lead | DVC setup, 7 data quality checks, data cleaning pipeline |
| 2 | `S24CSEU1841` | **Arpit Chaudhary** | Model Lead | Feature engineering, MLflow tracking, model registry, holdout predictions |
| 3 | `S24CSEU1843` | **Divy Mathur** | Service Lead | FastAPI application, Pydantic schemas, client rules, pytest test suite |
| 4 | `S24CSEU1853` | **Kunal** | Ops Lead | CI/CD GitHub Actions, Docker containerization, Kubernetes manifests, drift & retraining |

---

## 2. Business Problem & Scenario

The **Jaipur Rooftop Solar Cooperative** operates decentralized solar installations on hundreds of rooftops across three major zones of Jaipur: `Old City`, `New Colony`, and `Industrial`.

Members need reliable daily forecasts of solar energy production (`energy_kwh`) to:
1. **Optimize Electricity Usage**: Shift energy-intensive loads (e.g., agricultural tube-wells, water pumps, industrial machinery, and household washing machines) to peak sunshine hours.
2. **Detect Underperforming Panels**: Rapidly identify anomalous drops in generation caused by accumulated dust, shading, inverter degradation, or grid faults.

This is framed as a supervised machine learning regression problem evaluated using **Mean Absolute Error (MAE)** in kilowatt-hours (kWh).

---

## 3. End-to-End MLOps System Architecture

```mermaid
flowchart TD
    subgraph Data_Layer ["1. Data Versioning & Validation"]
        RawData["Raw CSVs<br/>(train.csv, later.csv)"] --> DVC["DVC Tracking<br/>(.dvc pointer files)"]
        DVC --> Val["Data Validation<br/>(7 Data Checks)"]
        Val --> Clean["Reproducible Cleaning<br/>(data_cleaning.py)"]
        Clean --> Processed["Cleaned Datasets<br/>(data/processed/)"]
    end

    subgraph Modeling_Layer ["2. Feature Engineering & Experimentation"]
        Processed --> FE["Feature Engineering<br/>(ColumnTransformer)"]
        FE --> ModelTrain["Model Training & Val<br/>(Time-Series Split)"]
        ModelTrain --> MLflowTrack["MLflow Tracking<br/>(sqlite:///mlflow.db)"]
        MLflowTrack --> Registry["MLflow Model Registry<br/>(MP158_Rooftop_Solar)"]
        Registry --> Champion["Champion Model Artifact<br/>(models/model.joblib)"]
    end

    subgraph Serving_Layer ["3. Production Serving & Deployment"]
        Champion --> FastAPIApp["FastAPI Service<br/>(app/main.py)"]
        FastAPIApp --> JSONLogs["Structured JSON Logs<br/>(stdout)"]
        FastAPIApp --> DockerImg["Docker Image<br/>(mp158-api:1.0)"]
        DockerImg --> K8s["Kubernetes Deployment<br/>(2 Replicas, Service:80)"]
    end

    subgraph Monitoring_Loop ["4. Continuous Monitoring & Retraining Feedback Loop"]
        LaterData["New Batch: later.csv<br/>(July-August 2026)"] --> Drift["Drift Monitoring<br/>(10-Bin PSI per Feature)"]
        LaterData --> GroupMAE["Subgroup Performance<br/>(MAE by Area)"]
        Drift --> Retrain["Retraining Pipeline<br/>(v2 on Train + 70% Later)"]
        GroupMAE --> Retrain
        Retrain --> PromoCheck{"Promotion Rule<br/>MAE_v2 <= 0.88 * MAE_v1"}
        PromoCheck -- "Yes (>= 12% improvement)" --> Registry
        PromoCheck -- "No" --> RetainV1["Keep v1 as Champion"]
    end
```

---

## 4. Dataset Overview & Verified Fingerprints

All datasets are verified by SHA-256 cryptographic hashes:

| Dataset | Relative Path | Rows | Columns | SHA-256 Hash | Description |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Train** | `data/raw/train.csv` | 1,031 | 11 | `bae5cedb222f19fba288c6e891e2a09b1726076d42d88ea70c72e3fd76df3c7f` | Measurements from Jan 1, 2026 to Jun 30, 2026 (messy raw) |
| **Later** | `data/raw/later.csv` | 300 | 11 | `d10fb729cf2748fc3fb7a1a46731402e192a12b980c9f171e37e151a2e4ee002` | Production data from Jul 1, 2026 to Aug 31, 2026 |
| **Holdout** | `data/raw/holdout_features.csv` | 250 | 10 | `daa756b8ef17d025987accb6658508639452f90db423b1677b74328858597450` | Unlabeled evaluation features for Sep 1, 2026 to Sep 30, 2026 |

### Feature Dictionary

- `record_id`: Unique installation identifier (e.g. `R10001`).
- `date`: Measurement timestamp in `YYYY-MM-DD` format.
- `panel_area_m2`: Total surface area of rooftop solar array in square metres.
- `sunshine_hours`: Duration of bright sunshine in hours (raw has unit mixup in Old City).
- `temp_c`: Daily maximum ambient temperature in degrees Celsius.
- `dust_days`: Days elapsed since panels were manually cleaned (raw has sentinel `9999`).
- `panel_age_yr`: Age of solar array installation in years.
- `cloud_cover_pct`: Noon cloud cover percentage ($0\%$ to $100\%$).
- `roof_type`: Architectural mounting style (`sloped`, `flat`, `tin`).
- `area`: Jaipur geographic zone (`Industrial`, `New Colony`, `Old City`).
- `energy_kwh`: **Target variable**. Total energy produced during the day in kWh.

---

## 5. Seven Data Quality Investigations & Results

The data validation script (`src/mp158/data_validation.py`) programmatically tested `train.csv` for the seven potential data flaws:

| Problem Kind | Present? | Detected Details | Handling Strategy in Pipeline |
| :--- | :---: | :--- | :--- |
| **1. Leaking Column** | **False** | Column: `null` | Feature columns in `train.csv` exactly match `holdout_features.csv`. No post-event data detected. |
| **2. Unit Mixup** | **True** | Column: `sunshine_hours`<br/>Group: `Old City`<br/>Factor: `60.0` | In Old City, duration was typed in **minutes** (mean $\approx 386.3\text{ min}$) instead of hours. Cleaned by dividing affected values by exactly **$60.0$**. |
| **3. Sentinel Value** | **True** | Column: `dust_days`<br/>Value: `9999`<br/>Count: `36` occurrences | `9999` represents unrecorded cleaning dates. Converted to `np.nan` and imputed via median in pipeline. |
| **4. Duplicate Rows** | **True** | Extra Count: `31` rows | Running `df.duplicated().sum()` detected 31 exact duplicate records. Removed in cleaning. |
| **5. Stuck Sensor** | **False** | Column: `null`<br/>Dates: `null` | No frozen or static consecutive sensor runs detected across dates. |
| **6. Target Typos** | **False** | Count: `null` | All target observations sit strictly in $[10.08, 50.86]\text{ kWh}$. No $10\times$ order-of-magnitude typos. |
| **7. Spelling Variants** | **True** | Column: `roof_type`<br/>True Levels: `3` | Raw data contained 18 casing and dot variations (`slo.`, `SLOPED`, `flat `, `FLAT`, `tin.`). Normalized to `3` canonical classes: `sloped`, `flat`, `tin`. |

---

## 6. Repository Layout

```
MP158-Rooftop-Solar-MLOps/
├── README.md                           # Master project documentation
├── requirements.txt                    # Pinned production dependencies
├── params.yaml                         # Centralized configuration parameters
├── Dockerfile                          # Production container specification
├── .dockerignore                       # Docker build exclusions
├── .gitignore                          # Git repository exclusions
├── mlflow.db                           # Committed SQLite tracking database
├── findings.yaml                       # Root findings file (synchronized)
├── data/
│   ├── raw/
│   │   ├── train.csv.dvc               # DVC pointer tracking raw train data
│   │   ├── later.csv.dvc               # DVC pointer tracking raw later data
│   │   └── holdout_features.csv        # Raw holdout evaluation features
│   └── processed/
│       ├── train_cleaned.csv           # Cleaned training dataset (1,000 rows)
│       └── later_cleaned.csv           # Cleaned production dataset (300 rows)
├── src/
│   └── mp158/
│       ├── __init__.py
│       ├── config.py                   # Configuration reader via yaml.safe_load()
│       ├── utils.py                    # SHA-256 and YAML utility helpers
│       ├── data_validation.py          # Seven data quality discovery functions
│       ├── data_cleaning.py            # Reproducible data cleaning pipeline
│       ├── feature_engineering.py      # ColumnTransformer preprocessing pipeline
│       ├── model_training.py           # Multi-model training and MLflow tracking
│       ├── model_evaluation.py         # MAE and subgroup evaluation metrics
│       ├── mlflow_tracking.py          # SQLite experiment tracker & registry
│       ├── drift_monitoring.py         # 10-bin PSI calculation & area MAE
│       ├── retraining.py               # v2 chronological retrain & 12% promotion
│       └── prediction.py               # Batch inference on holdout features
├── app/
│   ├── __init__.py
│   ├── main.py                         # FastAPI service (GET /health, POST /predict)
│   ├── schemas.py                      # Pydantic schemas with client validation
│   └── logging_config.py               # Single-line JSON logger to stdout
├── models/
│   └── model.joblib                    # Champion production model artifact
├── tests/
│   ├── __init__.py
│   ├── test_data_cleaning.py           # Unit tests for duplicate removal & unit mixup
│   ├── test_validation.py              # Unit tests for seven anomaly checkers
│   ├── test_model.py                   # Unit tests for pipeline fitting & evaluation
│   └── test_api.py                     # Integration tests via FastAPI TestClient
├── reports/
│   ├── findings.yaml                   # Verified findings form for grading
│   ├── data_quality_report.json        # Detailed data quality findings JSON
│   ├── model_comparison.json           # v1 candidate model comparison report
│   ├── drift_report.json               # PSI drift and subgroup performance report
│   └── final_audit.md                  # Comprehensive requirements compliance audit
├── predictions/
│   └── holdout_predictions.csv         # 250 holdout predictions (record_id,prediction)
├── notebooks/
│   └── exploration.ipynb               # Walkthrough notebook
├── k8s/
│   ├── deployment.yaml                 # 2 replicas, probes on /health, containerPort: 8000
│   └── service.yaml                    # Service: port 80 forwarding to targetPort 8000
├── .github/
│   └── workflows/
│       └── ci.yml                      # CI workflow: triggers on push, executes pytest
└── docs/
    ├── architecture.md                 # Detailed architectural specifications
    └── viva_preparation.md             # 41 viva questions with comprehensive answers
```

---

## 7. Model Selection & Experiment Tracking (MLflow)

All experiments are tracked to a SQLite database (`mlflow.db`) committed to the repository root.

- **Experiment Name**: `MP158_Rooftop_Solar_Energy`
- **Tracked Parameters**: `data_sha256` (`bae5cedb222f19fba288c6e891e2a09b1726076d42d88ea70c72e3fd76df3c7f`), model type, hyperparameters.
- **Validation Strategy**: Chronological Time-Series Split (80% Train [Jan 1 - May 24], 20% Val [May 24 - Jun 30]) to respect time ordering and eliminate lookahead bias.

### v1 Candidate Model Comparison

| Model | Val MAE (kWh) | Val RMSE | Val $R^2$ | MLflow Run ID | Selection Decision |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Linear Regression** | **1.4907** | **1.9427** | **0.9490** | `0095b5beb1ba4b60bd80cdfa8b040799` | **Selected as Champion (v1)** |
| Gradient Boosting | 1.8088 | 2.5029 | 0.9158 | `910521ff4da941959100744bba839ad6` | Higher validation error |
| HistGradientBoosting | 1.8849 | 2.5593 | 0.9120 | `4b7b19615f384902b9825e09b698fe0e` | Higher validation error |
| Random Forest | 2.6131 | 3.4357 | 0.8415 | `e7b155041f0f4cecb854b8b124a842b4` | Overfitting to train set |

The selected model was registered as version 1 of `MP158_Rooftop_Solar` and assigned the `@champion` alias.

---

## 8. Continuous Monitoring, Retraining & Promotion

When the production batch `later.csv` (July and August 2026) arrived:

### 1. Data Drift Analysis (Population Stability Index — 10 Bins)

Deriving 10 quantile bins from the reference training distribution:

| Numerical Feature | PSI Value | Interpretation ($<0.1$ Stable, $>0.2$ Significant Drift) |
| :--- | :---: | :--- |
| `temp_c` | **4.5697** | **Significant Drift (Most Drifted Feature)** — Summer to Monsoon transition |
| `panel_area_m2` | 0.0694 | Stable |
| `sunshine_hours` | 0.0475 | Stable |
| `panel_age_yr` | 0.0393 | Stable |
| `cloud_cover_pct` | 0.0353 | Stable |
| `dust_days` | 0.0309 | Stable |

### 2. Subgroup Performance Monitoring by Area

Evaluating model v1 on `later.csv` grouped by city sector:

- **Industrial**: MAE = **2.6008 kWh**
- **New Colony**: MAE = **2.6578 kWh**
- **Old City**: MAE = **5.9927 kWh** (**Worst-Served Group**)

### 3. Chronological Retraining & 12% Promotion Rule

1. Sorted `later.csv` by date.
2. Chronological split: First 70% (210 rows, Jul 1 – Aug 14) for retraining; last 30% (90 rows, Aug 14 – Aug 31) for untouched check evaluation.
3. Model v2 trained on `train_cleaned.csv` (1,000 rows) + first 70% of `later_cleaned.csv` (210 rows) = 1,210 rows.
4. Evaluation on identical untouched 30% check dataset:
   - **MAE v1 on check**: `3.3004 kWh`
   - **MAE v2 on check**: `2.8351 kWh`
   - **Improvement**: **$14.10\%$**
   - **Promotion Threshold**: $\text{MAE}_{v1} \times 0.88 = 2.9044\text{ kWh}$

**Promotion Decision**: **`promote`** ($2.8351 \le 2.9044$). Model v2 was registered as version 2 of `MP158_Rooftop_Solar`, promoted to `@champion`, and serialized as `models/model.joblib`.

---

## 9. FastAPI Prediction Service & Client Validation

### Endpoints

- `GET /health`: Health status probe endpoint (`{"status": "ok"}`).
- `POST /predict`: Real-time inference endpoint requiring exactly the 8 operational features:
  - `panel_area_m2` (float, $> 0$)
  - `sunshine_hours` (float, $\ge 1.0$)
  - `temp_c` (float, $\le 75.0$)
  - `dust_days` (float, $\ge 0$)
  - `panel_age_yr` (float, $\ge 0$)
  - `cloud_cover_pct` (float, $0$–$100$)
  - `roof_type` (string: `sloped`, `flat`, `tin`)
  - `area` (string: `Industrial`, `New Colony`, `Old City`)

### Client Validation Rules (HTTP 422 Rejection)

Enforced via Pydantic schema validation:
1. `temp_c > 75.0` is impossible in Jaipur and rejected with HTTP 422 before reaching the model.
2. `sunshine_hours < 1.0` is always a typing error and rejected with HTTP 422 before reaching the model.
3. Extra or missing fields are strictly forbidden (`extra="forbid"`).

### Structured JSON Logging

Every prediction is logged as a single-line JSON object directly to `stdout`:
```json
{"event": "prediction", "model_version": "2", "prediction": 26.94, "status": "success"}
```

---

## 10. Containerization & Kubernetes Deployment

### Docker

- **Base Image**: `python:3.12-slim`
- **Image Tag**: `mp158-api:1.0`

Build and run:
```bash
docker build -t mp158-api:1.0 .
docker run -p 8000:8000 mp158-api:1.0
```

Verify service:
```bash
curl http://localhost:8000/health
```

### Kubernetes

- **Deployment**: `k8s/deployment.yaml` (`name: mp158-api`, `replicas: 2`, `image: mp158-api:1.0`, container port `8000`).
- **Probes**: Readiness probe (`initialDelaySeconds: 5`) and Liveness probe (`initialDelaySeconds: 15`). Liveness waits longer than readiness.
- **Service**: `k8s/service.yaml` (`name: mp158-svc`, service port `80` forwarding to target port `8000`).

Apply manifests:
```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

---

## 11. Local Execution & Verification Guide

### 1. Setup Environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Execute Full Pipeline
```bash
# 1. Run data validation checks
python -m mp158.data_validation

# 2. Run data cleaning pipeline
python -m mp158.data_cleaning

# 3. Train models and track experiments in MLflow
python -m mp158.model_training

# 4. Run drift monitoring (PSI and MAE by group)
python -m mp158.drift_monitoring

# 5. Run retraining and promotion evaluation
python -m mp158.retraining

# 6. Generate holdout predictions
python -m mp158.prediction
```

### 3. Run Pytest Suite
```bash
pytest -v
```

### 4. Launch FastAPI Server Locally
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger documentation is available at: `http://localhost:8000/docs`.

---

## 12. Limitations & Future Roadmap

1. **Seasonal Weather Horizon**: The training dataset covers January through June, while retraining introduces July and August. Incorporating monsoon precipitation and humidity data would enhance extreme weather robustness.
2. **Online Learning**: Transitioning from batch retraining to a scheduled automated Kubeflow / Airflow pipeline triggered whenever PSI exceeds $0.20$.
3. **Advanced Shadow Modeling**: Integrating rooftop geometric azimuth and solar angle features for complex multi-story urban environments.
