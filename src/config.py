"""
Configuration module for the Quantum-Classical Disease Risk Stratification Pipeline.
Provides a unified, config-driven experiment interface supporting YAML and JSON serialization.
"""

import os
import json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional


@dataclass
class PipelineConfig:
    """Master configuration for hybrid VQC experiments and benchmarks."""
    
    # Dataset Configuration
    dataset_name: str = "pima"  # Options: 'pima', 'breast_cancer', 'heart_disease', 'ionosphere'
    data_dir: str = "data"
    test_size: float = 0.20
    random_state: int = 42
    n_features_vqc: int = 4  # Qubit dimensionality via PCA
    
    # Primary Quantum Model Configuration
    n_qubits: int = 4
    n_layers: int = 2
    ansatz_type: str = "strongly_entangling"
    optimizer: str = "COBYLA"
    max_iter: int = 60
    batch_size: int = 64
    
    # Circuit Compression & Surgery Configuration
    pruning_ratios: List[float] = field(default_factory=lambda: [0.20, 0.40])
    surgery_strengths: List[str] = field(default_factory=lambda: ["mild", "standard", "progressive"])
    surgery_scoring: str = "product"  # Options: 'product', 'magnitude', 'random'
    finetune_iter: int = 45
    
    # Noise Simulation Configuration
    noise_levels: List[float] = field(default_factory=lambda: [0.0, 0.001, 0.005, 0.01, 0.02])
    
    # Statistical Rigor Configuration
    seeds: List[int] = field(default_factory=lambda: [42, 10, 101, 777, 999, 123, 256, 512, 888, 1234])
    
    # Multi-Dataset Benchmark Configuration
    multi_datasets: List[str] = field(default_factory=lambda: [
        "pima", "breast_cancer", "heart_disease", "ionosphere"
    ])
    
    # Execution Toggles
    run_classical_baselines: bool = True
    run_circuit_grid: bool = True
    run_compression_suite: bool = True
    run_surgery_suite: bool = True
    run_layer_scoring_ablation: bool = True
    run_explainability: bool = True
    run_calibration: bool = True
    run_noise_study: bool = True
    run_statistical_study: bool = True
    run_multi_dataset_benchmark: bool = False
    run_ablation_study: bool = False
    
    # Output Directories
    output_dir: str = "results"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
        
    def save_json(self, file_path: str) -> None:
        """Save configuration to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=4)
            
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PipelineConfig":
        """Instantiate configuration from dictionary."""
        valid_keys = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)
        
    @classmethod
    def from_json(cls, file_path: str) -> "PipelineConfig":
        """Load configuration from JSON file."""
        with open(file_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls.from_dict(d)
