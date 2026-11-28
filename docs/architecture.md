# MP158 System Architecture Specification

**Project**: Rooftop Solar Energy Prediction — Jaipur  
**Group**: G177 (Batch 47)  
**Problem**: MP158  

---

## 1. Architectural Overview

The MP158 MLOps platform is designed around four interconnected tiers:

1. **Ingestion & DVC** — source telemetry is versioned and quality-checked before training.
2. **Features & MLflow Registry** — feature engineering, experimentation, and the champion-model registry are managed together.
3. **FastAPI, Docker & Kubernetes Serving** — the prediction API runs in a container and is served by two Kubernetes replicas behind a Service.
4. **Drift Monitoring & Retraining Feedback Loop** — production data is evaluated for drift and feeds the controlled retraining decision.

```
[Raw Telemetry] -> [DVC Version Control] -> [Validation: 7 Checks] -> [Clean Pipeline]
                                                                             |
[FastAPI /predict] <- [Champion Model Artifact] <- [MLflow Registry] <- [Sklearn Training]
       |
[Docker Container] -> [Kubernetes Cluster (2 Replicas)]
       |
[Structured JSON Logs] -> [Prometheus / Elastic Observability]
       ^
       |
[later.csv Production Batch] -> [PSI Drift (10 Bins)] -> [Retraining v2] -> [12% Promotion Rule]
```

---

## 2. Component Specifications

### 2.1 Data Processing & Versioning
- **DVC Core**: Data tracked in `.dvc` files (`train.csv.dvc`, `later.csv.dvc`). Raw data excluded from git via `data/raw/.gitignore`.
- **Validation Engine**: Modular detection functions in `src/mp158/data_validation.py` generating `reports/data_quality_report.json`.
- **Cleaning Engine**: `src/mp158/data_cleaning.py` applying deduplication, unit transformation ($60.0\times$ division for Old City sunshine), sentinel replacement ($9999 \to \text{NaN}$), and categorical normalization.

### 2.2 Model Lifecycle & Tracking
- **Feature Pipeline**: `src/mp158/feature_engineering.py` combining `ColumnTransformer` with median imputation, standard scaling, and one-hot encoding.
- **Tracking Database**: `sqlite:///mlflow.db` committed to git root, logging `data_sha256`, metrics (`mae`), hyperparameters, and cloudpickle artifacts.
- **Model Registry**: Registered model `MP158_Rooftop_Solar` with active `@champion` alias pointer.

### 2.3 Serving & Deployment
- **API Runtime**: FastAPI application running on Uvicorn (`app.main:app`).
- **Validation Layer**: Pydantic schema enforcing `temp_c <= 75.0` and `sunshine_hours >= 1.0`.
- **Telemetry**: Python `logging` with `JSONFormatter` writing events to `stdout`.
- **Container**: `mp158-api:1.0` built on `python:3.12-slim`.
- **Kubernetes**: 2 replicas, readiness probe on `/health` (5s delay), liveness probe on `/health` (15s delay), Service routing port 80 to 8000.

### 2.4 Monitoring & Retraining
- **PSI Engine**: 10-bin Population Stability Index computed on all 6 numeric features.
- **Geographical Breakdown**: MAE tracked across `Industrial`, `New Colony`, and `Old City`.
- **Retraining Logic**: Chronological 70/30 split on `later.csv`, retrained model v2 evaluated against v1 on check set with 12% improvement threshold.
