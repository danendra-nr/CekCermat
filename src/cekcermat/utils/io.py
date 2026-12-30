"""I/O and configuration helper utilities for CekCermat."""
import json
import os
from typing import Any, Dict
import yaml


def ensure_parent(path: str) -> None:
    """Create parent directory for a file path if it does not exist."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def load_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_json(data: Dict[str, Any], path: str, indent: int = 4) -> None:
    """Save a dictionary as formatted JSON."""
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(path: str) -> Dict[str, Any]:
    """Load a JSON file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
