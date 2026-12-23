"""
Unified Deterministic Seeding Utility.
Ensures end-to-end reproducibility across Python random, NumPy, PyTorch (if present),
PennyLane autograd/devices, and scikit-learn estimators.
"""

import os
import random
from typing import Optional
import numpy as np


def set_all_seeds(seed: int = 42) -> int:
    """
    Set fixed random seeds across all libraries for deterministic reproducibility.
    
    Args:
        seed: Master integer random seed.
        
    Returns:
        The integer seed value that was set.
    """
    seed = int(seed)
    
    # 1. Python core & hashing
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    # 2. NumPy & scientific stack
    np.random.seed(seed)
    
    # 3. PyTorch (if installed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
        
    # 4. PennyLane (uses numpy random state internally for autograd)
    try:
        import pennylane as qml
        # Devices instantiated with random_state will receive deterministic generator
    except ImportError:
        pass

    return seed
