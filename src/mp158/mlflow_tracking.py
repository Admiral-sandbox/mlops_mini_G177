"""MLflow experiment tracking and model registry management for MP158 Rooftop Solar Energy.
Configures SQLite backend and champion alias tracking.
"""
import logging
from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import mlflow
from mlflow.tracking import MlflowClient

from mp158.config import get_project_root, load_params
from mp158.utils import compute_sha256, load_yaml, save_yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def setup_mlflow(params: Optional[Dict[str, Any]] = None) -> str:
    """Configure MLflow with SQLite backend uri."""
    if params is None:
        params = load_params()
    root = get_project_root()
    db_uri = f"sqlite:///{root / 'mlflow.db'}"
    mlflow.set_tracking_uri(db_uri)
    logger.info(f"MLflow tracking URI configured: {db_uri}")
    return db_uri


def get_or_create_experiment(experiment_name: str) -> str:
    """Create MLflow experiment if not exists, returning experiment_id."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(experiment_name)
        logger.info(f"Created new MLflow experiment '{experiment_name}' with ID: {experiment_id}")
    else:
        experiment_id = experiment.experiment_id
        logger.info(f"Using existing MLflow experiment '{experiment_name}' (ID: {experiment_id})")
    mlflow.set_experiment(experiment_name)
    return experiment_id


def log_experiment_run(
    model_name: str,
    pipeline: Any,
    hyperparameters: Dict[str, Any],
    metrics: Dict[str, float],
    params: Optional[Dict[str, Any]] = None,
    tags: Optional[Dict[str, str]] = None,
) -> str:
    """Log a complete training run to MLflow with parameters, metrics, and artifact.
    
    Logs:
    - data_sha256 (hash of original raw train.csv)
    - model architecture and hyperparameters
    - MAE and other evaluation metrics
    - pipeline artifact
    
    Returns:
        The run_id of the completed run.
    """
    if params is None:
        params = load_params()

    setup_mlflow(params)
    exp_name = params["tracking"]["experiment_name"]
    get_or_create_experiment(exp_name)

    root = get_project_root()
    raw_train_file = root / params["paths"]["raw_train"]
    data_sha = compute_sha256(raw_train_file)

    run_tags = {
        "project": params["project"]["id"],
        "group_id": params["project"]["group_id"],
        "model_name": model_name,
    }
    if tags:
        run_tags.update(tags)

    with mlflow.start_run(run_name=model_name) as run:
        run_id = run.info.run_id
        logger.info(f"Logging MLflow run '{model_name}' (Run ID: {run_id})...")

        # Log parameters
        mlflow.log_param("data_sha256", data_sha)
        mlflow.log_param("model_type", model_name)
        for param_k, param_v in hyperparameters.items():
            mlflow.log_param(param_k, str(param_v))

        # Log metrics
        for metric_k, metric_v in metrics.items():
            mlflow.log_metric(metric_k, float(metric_v))

        # Log tags
        mlflow.set_tags(run_tags)

        # Log model artifact with cloudpickle fallback
        try:
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                serialization_format="cloudpickle",
            )
        except Exception as e:
            logger.warning(f"Standard log_model failed: {e}. Saving via joblib artifact.")
            tmp_art = root / "reports" / f"{model_name}.joblib"
            joblib.dump(pipeline, tmp_art)
            mlflow.log_artifact(str(tmp_art), artifact_path="model")

    return run_id


def register_and_promote_model(
    model_name: str,
    run_id: str,
    version_alias: str = "champion",
    registered_model_name: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
) -> int:
    """Register model in MLflow Model Registry and assign alias (e.g. champion).
    
    Returns:
        The model version number as integer.
    """
    if params is None:
        params = load_params()

    setup_mlflow(params)
    if registered_model_name is None:
        registered_model_name = params["tracking"]["registered_model_name"]

    client = MlflowClient()
    model_uri = f"runs:/{run_id}/model"

    logger.info(f"Registering model from {model_uri} as '{registered_model_name}'...")
    model_version = mlflow.register_model(model_uri=model_uri, name=registered_model_name)
    version_num = int(model_version.version)

    # Set alias
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=version_alias,
        version=str(version_num),
    )
    logger.info(
        f"Assigned alias '{version_alias}' to version {version_num} "
        f"of registered model '{registered_model_name}'"
    )

    # Update findings.yaml tracking section
    update_tracking_findings(
        experiment_name=params["tracking"]["experiment_name"],
        best_run_id=run_id,
        registered_model_name=registered_model_name,
        champion_version=str(version_num),
        params=params,
    )

    return version_num


def update_tracking_findings(
    experiment_name: str,
    best_run_id: str,
    registered_model_name: str,
    champion_version: str,
    params: Dict[str, Any],
) -> None:
    """Update tracking section of findings.yaml."""
    root = get_project_root()
    findings_file = root / params["paths"]["findings_path"]
    root_findings = root / params["paths"]["root_findings_path"]

    for fpath in [findings_file, root_findings]:
        if fpath.exists():
            data = load_yaml(fpath)
            data["tracking"]["experiment_name"] = experiment_name
            data["tracking"]["best_run_id"] = best_run_id
            data["tracking"]["registered_model_name"] = registered_model_name
            data["tracking"]["champion_version"] = champion_version
            save_yaml(data, fpath)
            logger.info(f"Updated tracking findings in {fpath}")
