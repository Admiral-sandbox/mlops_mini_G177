"""Feature engineering and preprocessing pipelines for MP158 Rooftop Solar Energy.
Builds scikit-learn preprocessing pipelines using ColumnTransformer.
"""
from typing import Any, Dict, List, Optional, Tuple
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mp158.config import load_params


def get_feature_names(params: Optional[Dict[str, Any]] = None) -> Tuple[List[str], List[str]]:
    """Return numerical and categorical feature name lists."""
    if params is None:
        params = load_params()
    num_features = params["data"]["numerical_features"]
    cat_features = params["data"]["categorical_features"]
    return num_features, cat_features


def create_preprocessor(params: Optional[Dict[str, Any]] = None) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for preprocessing.
    
    Numerical pipeline:
    - SimpleImputer(strategy='median')
    - StandardScaler()
    
    Categorical pipeline:
    - SimpleImputer(strategy='most_frequent')
    - OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    
    Args:
        params: Configuration dictionary from params.yaml.
        
    Returns:
        Configured ColumnTransformer object.
    """
    if params is None:
        params = load_params()

    num_features = params["data"]["numerical_features"]
    cat_features = params["data"]["categorical_features"]
    impute_cfg = params["training"]["imputation"]

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=impute_cfg.get("numerical_strategy", "median"))),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy=impute_cfg.get("categorical_strategy", "most_frequent")),
            ),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_features),
            ("cat", cat_pipeline, cat_features),
        ],
        remainder="drop",
    )

    return preprocessor


def build_full_pipeline(model: Any, params: Optional[Dict[str, Any]] = None) -> Pipeline:
    """Wrap preprocessor and regressor model into a single end-to-end Pipeline.
    
    Args:
        model: Any scikit-learn regressor.
        params: Configuration dictionary.
        
    Returns:
        End-to-end scikit-learn Pipeline.
    """
    preprocessor = create_preprocessor(params)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", model),
        ]
    )
    return pipeline
