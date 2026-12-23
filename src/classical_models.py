"""
Classical Baseline Suite for Disease Risk Stratification.
Trains and evaluates 5 standard algorithms:
1. Logistic Regression
2. Support Vector Machine (RBF Kernel)
3. Random Forest
4. XGBoost
5. Multi-Layer Perceptron (MLP)

Reports Accuracy, Precision, Recall, F1-Score, ROC-AUC, and latency.
"""

import time
import os
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.utils import compute_metrics, save_model


def get_classical_models(random_state: int = 42) -> Dict[str, Any]:
    """Instantiate the suite of classical classifiers with calibrated hyperparameters."""
    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, random_state=random_state
        ),
        "SVM (RBF Kernel)": SVC(
            C=1.0, kernel="rbf", probability=True, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=6, min_samples_split=4, random_state=random_state
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
        ),
        "Multi-Layer Perceptron": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=random_state,
        ),
    }
    return models


def train_and_evaluate_classical(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_set_name: str = "8-Features",
    random_state: int = 42,
    save_dir: Optional[str] = "results/models"
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """
    Train all classical baseline models, compute evaluation metrics, and record prediction probabilities.
    
    Args:
        X_train: Training features.
        y_train: Training labels.
        X_test: Testing features.
        y_test: Testing labels.
        feature_set_name: Label distinguishing feature representation (e.g., '8-Features', '4-Features').
        random_state: Random state for reproducibility.
        save_dir: Directory where trained models are saved.
        
    Returns:
        metrics_df: DataFrame of performance metrics.
        trained_models: Dict of trained model instances.
        roc_data: Dict mapping model_name -> (y_test, y_prob) for ROC curve plotting.
    """
    models = get_classical_models(random_state=random_state)
    metrics_list = []
    trained_models = {}
    roc_data = {}
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        
    print(f"\n=======================================================")
    print(f"  Evaluating Classical Baselines on [{feature_set_name}]")
    print(f"=======================================================")
    
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        fit_time = time.time() - t0
        
        # Predictions and probabilities
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = model.decision_function(X_test)
            # MinMax normalize decision function to [0, 1] if needed
            y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-8)
            
        metrics = compute_metrics(y_test, y_pred, y_prob=y_prob, model_name=name)
        metrics["Feature Set"] = feature_set_name
        metrics["Fit Time (s)"] = round(fit_time, 4)
        
        metrics_list.append(metrics)
        trained_models[name] = model
        roc_data[name] = (y_test, y_prob)
        
        if save_dir:
            safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            save_path = os.path.join(save_dir, f"{safe_name}_{feature_set_name.lower()}.joblib")
            save_model(model, save_path)
            
        print(f"  {name:25s} | Acc: {metrics['Accuracy']:.4f} | F1: {metrics['F1-Score']:.4f} | ROC-AUC: {metrics['ROC-AUC']:.4f} ({fit_time:.3f}s)")
        
    metrics_df = pd.DataFrame(metrics_list)
    return metrics_df, trained_models, roc_data
