"""Configuration loader for MP158 MLOps project.
Reads params.yaml programmatically using yaml.safe_load().
"""
from pathlib import Path
from typing import Any, Dict
import yaml


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent.parent


def load_params(config_path: str = "params.yaml") -> Dict[str, Any]:
    """Load and parse parameters from YAML file.
    
    Args:
        config_path: Path to the params.yaml file relative to repo root.
        
    Returns:
        Dict containing all parsed configuration parameters.
    """
    root = get_project_root()
    full_path = root / config_path
    if not full_path.exists():
        raise FileNotFoundError(f"Configuration file not found at {full_path}")
    
    with open(full_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    return params


# Global configuration instance
PARAMS = load_params()
