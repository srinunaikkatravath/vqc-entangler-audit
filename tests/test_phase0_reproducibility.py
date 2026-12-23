"""
Unit tests for Phase 0 Reproducibility Infrastructure.
Verifies deterministic seeding, config parsing, config hashing, and artifact generation.
"""

import os
import json
import numpy as np
import pytest

from src.seed import set_all_seeds
from src.config_loader import load_config, get_config_hash
from run_experiment import run_single_seeded_experiment


def test_deterministic_seeding():
    """Verify set_all_seeds generates identical random arrays across invocations."""
    set_all_seeds(42)
    a1 = np.random.randn(10)
    
    set_all_seeds(123)
    b = np.random.randn(10)
    
    set_all_seeds(42)
    a2 = np.random.randn(10)
    
    assert np.allclose(a1, a2), "set_all_seeds failed to produce identical random arrays for seed=42"
    assert not np.allclose(a1, b), "set_all_seeds produced identical arrays for distinct seeds"


def test_config_loader():
    """Verify YAML configuration loader and deterministic SHA-256 config hash."""
    cfg = load_config("configs/default.yaml")
    assert "experiment" in cfg
    assert "federated" in cfg
    assert "model" in cfg
    assert cfg["model"]["n_qubits"] == 4
    
    # Hash check
    h1 = get_config_hash(cfg)
    h2 = get_config_hash(cfg)
    assert h1 == h2, "Config hash must be deterministic"
    assert len(h1) == 12, "Config hash must be 12 hex characters"


def test_smoke_experiment(tmp_path):
    """Verify run_single_seeded_experiment executes and logs all required artifacts."""
    cfg = load_config("configs/smoke_test.yaml")
    out_dir = str(tmp_path / "results")
    
    payload = run_single_seeded_experiment(config=cfg, seed=42, base_output_dir=out_dir)
    
    exp_dir = os.path.join(out_dir, "smoke_test", "42")
    assert os.path.exists(os.path.join(exp_dir, "metrics.json")), "metrics.json was not created"
    assert os.path.exists(os.path.join(exp_dir, "config.yaml")), "config.yaml was not created"
    assert os.path.exists(os.path.join(exp_dir, "provenance.json")), "provenance.json was not created"
    
    with open(os.path.join(exp_dir, "metrics.json"), "r") as f:
        data = json.load(f)
        assert data["seed"] == 42
        assert len(data["models"]) == 5
        assert "accuracy" in data["models"][0]
        assert "recall" in data["models"][0]
