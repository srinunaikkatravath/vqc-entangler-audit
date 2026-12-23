"""
Configuration Loading and Validation Module.
Parses YAML experiment configurations, merges CLI overrides, and computes
cryptographic SHA-256 hashes of resolved configurations for artifact provenance.
"""

import os
import json
import hashlib
from typing import Dict, Any, Optional
import yaml


def load_config(config_path: str = "configs/default.yaml", overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Load a YAML experiment configuration file and apply dictionary overrides.
    
    Args:
        config_path: Path to the .yaml configuration file.
        overrides: Optional nested dictionary of overrides.
        
    Returns:
        Resolved configuration dictionary.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
        
    if overrides:
        _deep_update(cfg, overrides)
        
    return cfg


def get_config_hash(config_dict: Dict[str, Any]) -> str:
    """
    Compute a deterministic SHA-256 hash of a configuration dictionary.
    
    Args:
        config_dict: Configuration dictionary.
        
    Returns:
        Hexadecimal SHA-256 hash string (first 12 characters).
    """
    canonical_json = json.dumps(config_dict, sort_keys=True, default=str)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:12]


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively update a nested dictionary."""
    for key, value in updates.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base
