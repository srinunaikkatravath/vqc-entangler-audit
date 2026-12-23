"""
Data Preprocessing Module for Quantum-Classical Disease Risk Stratification.
Handles dataset acquisition, biological zero value imputation without data leakage,
stratified train-test partitioning, feature scaling, dimensionality alignment (4 & 6 qubits),
and [0, pi] angle normalization for PennyLane Angle Embedding.
"""

import os
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif

# Dataset standard URLs
DATASET_URLS = [
    "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv",
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
]

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]
TARGET_COLUMN = "Outcome"

# Physiologically invalid zeros
ZERO_IMPUTATION_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

DATASET_CATALOG = {
    "pima": {
        "display_name": "Pima Indians Diabetes",
        "domain": "Medical (Endocrinology)",
        "target_desc": "Type 2 Diabetes Onset (Outcome=1)",
        "default_file": "data/diabetes.csv",
    },
    "breast_cancer": {
        "display_name": "Wisconsin Breast Cancer (Diagnostic)",
        "domain": "Medical (Oncology)",
        "target_desc": "Malignant / Positive Biopsy (target=1)",
        "default_file": "data/breast_cancer.csv",
    },
    "heart_disease": {
        "display_name": "Heart Disease (Cleveland / Statlog)",
        "domain": "Medical (Cardiology)",
        "target_desc": "Heart Disease Present (class=1)",
        "default_file": "data/heart_disease.csv",
    },
    "kidney_disease": {
        "display_name": "Chronic Kidney Disease (CKD)",
        "domain": "Medical (Nephrology)",
        "target_desc": "Kidney Pathology Present (classification=1)",
        "default_file": "data/kidney_disease.csv",
    },
    "ionosphere": {
        "display_name": "Ionosphere Radar Benchmark",
        "domain": "Physical / Radar Benchmark",
        "target_desc": "Radar Signal Return Type (class=1)",
        "default_file": "data/ionosphere.csv",
    },
}


@dataclass
class PreprocessedData:
    """Container for processed dataset splits, quantum angle features, and transformers."""
    # Full 8-feature arrays
    X_train_full: np.ndarray
    X_test_full: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    
    # 4-qubit [0, pi] angle features (Primary)
    X_train_4q: np.ndarray
    X_test_4q: np.ndarray
    
    # 6-qubit [0, pi] angle features (Secondary)
    X_train_6q: np.ndarray
    X_test_6q: np.ndarray
    
    # Feature names
    feature_names: List[str]
    feature_names_4q: List[str]
    feature_names_6q: List[str]
    
    # Fitted pipelines/transformers
    imputer: SimpleImputer
    scaler: StandardScaler
    reducer_4q: Any
    angle_scaler_4q: MinMaxScaler
    reducer_6q: Any
    angle_scaler_6q: MinMaxScaler


def download_dataset(target_path: str = "data/diabetes.csv") -> str:
    """
    Download Pima Indians Diabetes dataset if not already present locally.
    
    Args:
        target_path: Path where diabetes.csv should be stored.
        
    Returns:
        Absolute or relative path to downloaded CSV file.
    """
    if os.path.exists(target_path) and os.path.getsize(target_path) > 1000:
        return target_path
        
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    
    download_success = False
    for url in DATASET_URLS:
        try:
            print(f"Downloading Pima Indians Diabetes dataset from {url}...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as response, open(target_path, "wb") as out_file:
                data = response.read()
                out_file.write(data)
                
            # Verify file format
            test_df = pd.read_csv(target_path, header=None if "pima-indians-diabetes.data" in url else 0)
            if test_df.shape[1] == 9:
                if "pima-indians-diabetes.data" in url:
                    test_df.columns = FEATURE_COLUMNS + [TARGET_COLUMN]
                    test_df.to_csv(target_path, index=False)
                download_success = True
                print(f"Successfully downloaded and verified {target_path} ({len(test_df)} records).")
                break
        except Exception as e:
            print(f"Failed to download from {url}: {e}")
            
    if not download_success:
        raise RuntimeError("Unable to download Pima Indians Diabetes dataset from mirror sources.")
        
    return target_path


def load_raw_data(data_path: Optional[str] = None, dataset_name: str = "pima") -> Tuple[pd.DataFrame, List[str], str, List[str]]:
    """
    Load raw dataset from CSV or download if absent.
    Returns:
        (df, feature_cols, target_col, zero_imputation_cols)
    """
    dataset_name_clean = dataset_name.lower().strip()
    
    if dataset_name_clean in ["pima", "diabetes"]:
        actual_path = data_path if (data_path and os.path.exists(data_path)) else "data/diabetes.csv"
        if not os.path.exists(actual_path):
            actual_path = download_dataset(actual_path)
        df = pd.read_csv(actual_path)
        return df, FEATURE_COLUMNS, TARGET_COLUMN, ZERO_IMPUTATION_COLS

    elif dataset_name_clean in ["breast_cancer", "cancer", "wisconsin"]:
        csv_path = data_path if (data_path and os.path.exists(data_path)) else "data/breast_cancer.csv"
        if not os.path.exists(csv_path):
            from sklearn.datasets import load_breast_cancer
            bc = load_breast_cancer(as_frame=True)
            df = bc.frame
            os.makedirs("data", exist_ok=True)
            df.to_csv(csv_path, index=False)
        else:
            df = pd.read_csv(csv_path)
        target_col = "target" if "target" in df.columns else df.columns[-1]
        feat_cols = [c for c in df.columns if c != target_col]
        return df, feat_cols, target_col, []

    elif dataset_name_clean in ["heart", "heart_disease", "cleveland"]:
        csv_path = data_path if (data_path and os.path.exists(data_path)) else "data/heart_disease.csv"
        if not os.path.exists(csv_path):
            from sklearn.datasets import fetch_openml
            heart = fetch_openml("heart-statlog", version=1, as_frame=True, parser="auto")
            df = heart.frame.copy()
            t_col = heart.target_names[0]
            df[t_col] = (df[t_col].astype(str).str.lower() == "present").astype(int)
            os.makedirs("data", exist_ok=True)
            df.to_csv(csv_path, index=False)
        else:
            df = pd.read_csv(csv_path)
        target_col = "class" if "class" in df.columns else df.columns[-1]
        feat_cols = [c for c in df.columns if c != target_col]
        return df, feat_cols, target_col, []

    elif dataset_name_clean in ["kidney", "kidney_disease", "ckd", "chronic_kidney_disease"]:
        csv_path = data_path if (data_path and os.path.exists(data_path)) else "data/kidney_disease.csv"
        if not os.path.exists(csv_path):
            alt_path = "data/chronic_kidney_disease.csv"
            if os.path.exists(alt_path):
                csv_path = alt_path
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Kidney disease dataset not found at {csv_path}.")
        df = pd.read_csv(csv_path)
        target_col = "classification" if "classification" in df.columns else df.columns[-1]
        if df[target_col].dtype == object or isinstance(df[target_col].iloc[0], str):
            df[target_col] = df[target_col].astype(str).str.strip().str.lower().apply(
                lambda x: 1 if ("ckd" in x and "not" not in x) or x in ["1", "true", "yes"] else 0
            )
        feat_cols = [c for c in df.columns if c != target_col]
        zero_impute = [c for c in ["bp", "bgr", "bu", "sc", "hemo"] if c in feat_cols]
        return df, feat_cols, target_col, zero_impute

    elif dataset_name_clean in ["ionosphere", "iono", "radar"]:
        csv_path = data_path if (data_path and os.path.exists(data_path)) else "data/ionosphere.csv"
        if not os.path.exists(csv_path):
            from sklearn.datasets import fetch_openml
            iono = fetch_openml("ionosphere", version=1, as_frame=True, parser="auto")
            df = iono.frame.copy()
            t_col = iono.target_names[0]
            df[t_col] = (df[t_col].astype(str).str.lower() == "g").astype(int)
            os.makedirs("data", exist_ok=True)
            df.to_csv(csv_path, index=False)
        else:
            df = pd.read_csv(csv_path)
        target_col = "class" if "class" in df.columns else df.columns[-1]
        feat_cols = [c for c in df.columns if c != target_col]
        return df, feat_cols, target_col, []

    else:
        # Fallback to direct CSV loading
        actual_path = data_path if data_path else f"data/{dataset_name}.csv"
        df = pd.read_csv(actual_path)
        target_col = df.columns[-1]
        feat_cols = [c for c in df.columns if c != target_col]
        return df, feat_cols, target_col, []


def prepare_dataset(
    dataset_name: str = "pima",
    data_path: Optional[str] = None,
    test_size: float = 0.20,
    random_state: int = 42,
    reduction_method: str = "pca"  # "pca" or "select_k_best"
) -> PreprocessedData:
    """
    End-to-end data pipeline with strict leakage prevention across tabular benchmarks:
    - Pima Indians Diabetes ("pima")
    - Wisconsin Breast Cancer ("breast_cancer")
    - Heart Disease UCI ("heart_disease")
    - Ionosphere Radar Benchmark ("ionosphere")

    1. Replaces biological zeroes with NaN (for Pima).
    2. Splits into stratified train-test sets (80:20).
    3. Fits median imputer strictly on X_train, transforms X_train and X_test.
    4. Fits StandardScaler strictly on X_train, transforms X_train and X_test.
    5. Fits Dimensionality alignment (4-features and 6-features) strictly on X_train.
    6. Fits MinMaxScaler(0, pi) strictly on X_train to prepare Angle Embedding inputs.
    
    Returns:
        PreprocessedData dataclass containing all splits and transformers.
    """
    if data_path is None:
        data_path = "data/diabetes.csv" if dataset_name == "pima" else f"data/{dataset_name}.csv"
        
    df, feature_cols, target_col, zero_cols = load_raw_data(data_path=data_path, dataset_name=dataset_name)
    
    # 1. Biological zero replacement if applicable
    df_clean = df.copy()
    for col in zero_cols:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].replace(0, np.nan)
            
    X = df_clean[feature_cols]
    y = df_clean[target_col].values.astype(int)
    
    # 2. Stratified train-test split (80:20)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # 3. Median imputation strictly on training data
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train_raw)
    X_test_imp = imputer.transform(X_test_raw)
    
    # 4. Standard Scaling strictly on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)
    
    # 5. Dimensionality Alignment for Quantum circuits
    # 4 Features (Primary Quantum configuration)
    n_feats = X_train_scaled.shape[1]
    k_4 = min(4, n_feats)
    k_6 = min(6, n_feats)
    
    if reduction_method == "pca":
        reducer_4q = PCA(n_components=k_4, random_state=random_state)
        feature_names_4q = [f"PC_{i+1}" for i in range(k_4)]
        X_train_red_4 = reducer_4q.fit_transform(X_train_scaled)
        X_test_red_4 = reducer_4q.transform(X_test_scaled)
        
        reducer_6q = PCA(n_components=k_6, random_state=random_state)
        feature_names_6q = [f"PC_{i+1}" for i in range(k_6)]
        X_train_red_6 = reducer_6q.fit_transform(X_train_scaled)
        X_test_red_6 = reducer_6q.transform(X_test_scaled)
    else:
        reducer_4q = SelectKBest(score_func=f_classif, k=k_4)
        X_train_red_4 = reducer_4q.fit_transform(X_train_scaled, y_train)
        X_test_red_4 = reducer_4q.transform(X_test_scaled)
        mask_4 = reducer_4q.get_support()
        feature_names_4q = [feature_cols[i] for i, val in enumerate(mask_4) if val]
        
        reducer_6q = SelectKBest(score_func=f_classif, k=k_6)
        X_train_red_6 = reducer_6q.fit_transform(X_train_scaled, y_train)
        X_test_red_6 = reducer_6q.transform(X_test_scaled)
        mask_6 = reducer_6q.get_support()
        feature_names_6q = [feature_cols[i] for i, val in enumerate(mask_6) if val]
        
    # 6. Normalize to [0, pi] for Angle Embedding (with clipping to prevent out-of-range angles on test)
    angle_scaler_4q = MinMaxScaler(feature_range=(0.0, np.pi))
    X_train_4q = np.clip(angle_scaler_4q.fit_transform(X_train_red_4), 0.0, np.pi)
    X_test_4q = np.clip(angle_scaler_4q.transform(X_test_red_4), 0.0, np.pi)

    angle_scaler_6q = MinMaxScaler(feature_range=(0.0, np.pi))
    X_train_6q = np.clip(angle_scaler_6q.fit_transform(X_train_red_6), 0.0, np.pi)
    X_test_6q = np.clip(angle_scaler_6q.transform(X_test_red_6), 0.0, np.pi)
    
    return PreprocessedData(
        X_train_full=X_train_scaled,
        X_test_full=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        X_train_4q=X_train_4q,
        X_test_4q=X_test_4q,
        X_train_6q=X_train_6q,
        X_test_6q=X_test_6q,
        feature_names=feature_cols,
        feature_names_4q=feature_names_4q,
        feature_names_6q=feature_names_6q,
        imputer=imputer,
        scaler=scaler,
        reducer_4q=reducer_4q,
        angle_scaler_4q=angle_scaler_4q,
        reducer_6q=reducer_6q,
        angle_scaler_6q=angle_scaler_6q,
    )


def list_available_datasets() -> List[str]:
    """Return list of supported dataset keys."""
    return list(DATASET_CATALOG.keys())


def get_dataset_summary(dataset_name: str = "pima") -> Dict[str, Any]:
    """Return dictionary with clinical metadata, sample count, and class balance for a dataset."""
    df, feature_cols, target_col, zero_cols = load_raw_data(dataset_name=dataset_name)
    n_pos = int((df[target_col].astype(int) == 1).sum())
    n_neg = int((df[target_col].astype(int) == 0).sum())
    total = len(df)
    meta = DATASET_CATALOG.get(dataset_name, {
        "display_name": dataset_name.replace("_", " ").title(),
        "domain": "Medical / Scientific",
        "target_desc": f"{target_col}=1",
    })
    return {
        "dataset_key": dataset_name,
        "display_name": meta["display_name"],
        "domain": meta["domain"],
        "target_description": meta.get("target_desc", f"{target_col}=1"),
        "total_samples": total,
        "n_features_raw": len(feature_cols),
        "positive_cases": n_pos,
        "negative_cases": n_neg,
        "prevalence": round(n_pos / max(1, total), 4),
        "biological_zero_cols": zero_cols,
    }


class FederatedPreprocessor:
    """
    Decentralized, leak-free preprocessing engine for federated clinical tabular data.
    Computes global scalers and covariance-based PCA using only client sufficient statistics
    (sample counts, first-order sums, and second-order outer product matrices) without
    centralizing raw patient features.
    """

    def __init__(self, n_components: int = 4):
        self.n_components = n_components
        self.mean_ = None
        self.std_ = None
        self.components_ = None
        self.min_vals_ = None
        self.max_vals_ = None

    def fit_from_clients(self, client_data_list: List[np.ndarray]) -> "FederatedPreprocessor":
        """
        Fit federated standardization, covariance PCA, and angle bounds from local client matrices.
        """
        total_n = sum(len(X_k) for X_k in client_data_list)
        d = client_data_list[0].shape[1]

        # Step 1: Federated Mean and Variance aggregation
        sum_x = np.zeros(d, dtype=float)
        sum_x2 = np.zeros(d, dtype=float)
        for X_k in client_data_list:
            sum_x += np.sum(X_k, axis=0)
            sum_x2 += np.sum(X_k ** 2, axis=0)

        self.mean_ = sum_x / total_n
        var_x = (sum_x2 / total_n) - (self.mean_ ** 2)
        self.std_ = np.sqrt(np.maximum(var_x, 1e-8))

        # Step 2: Federated Covariance-based PCA aggregation
        scatter_matrix = np.zeros((d, d), dtype=float)
        for X_k in client_data_list:
            X_k_std = (X_k - self.mean_) / self.std_
            scatter_matrix += X_k_std.T @ X_k_std

        cov_matrix = scatter_matrix / total_n
        eigvals, eigvecs = np.linalg.eigh(cov_matrix)
        # Sort descending by eigenvalue
        idx = np.argsort(eigvals)[::-1]
        self.components_ = eigvecs[:, idx[: self.n_components]].T  # shape: (n_components, d)

        # Step 3: Federated Angle Bounds [0, pi]
        min_proj = np.full(self.n_components, np.inf)
        max_proj = np.full(self.n_components, -np.inf)
        for X_k in client_data_list:
            X_k_std = (X_k - self.mean_) / self.std_
            Z_k = X_k_std @ self.components_.T
            min_proj = np.minimum(min_proj, np.min(Z_k, axis=0))
            max_proj = np.maximum(max_proj, np.max(Z_k, axis=0))

        self.min_vals_ = min_proj
        self.max_vals_ = max_proj
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform patient features into [0, pi] quantum angle embedding inputs."""
        X_std = (X - self.mean_) / self.std_
        Z = X_std @ self.components_.T
        diff = np.maximum(self.max_vals_ - self.min_vals_, 1e-8)
        angles = np.pi * np.clip((Z - self.min_vals_) / diff, 0.0, 1.0)
        return angles


