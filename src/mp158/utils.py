"""Utility functions for MP158 MLOps project."""
import hashlib
from pathlib import Path
from typing import Any, Dict
import yaml


def compute_sha256(file_path: str | Path) -> str:
    """Compute the SHA-256 hash of a file.
    
    Args:
        file_path: Path to the file.
        
    Returns:
        Hexadecimal SHA-256 hash string.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_yaml(file_path: str | Path) -> Dict[str, Any]:
    """Load YAML file using yaml.safe_load."""
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_yaml(data: Dict[str, Any], file_path: str | Path) -> None:
    """Save dictionary to YAML file maintaining formatting."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
