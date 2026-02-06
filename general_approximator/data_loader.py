"""
Data loading and preprocessing for JSON datasets.

Functions:
    load_json(path: str) -> List[Dict]
    extract_features(data, feature_keys?) -> np.ndarray
    extract_outputs(data) -> np.ndarray
    validate_data(data) -> None
    normalize(X) -> (X_norm, mean, std)
    denormalize(X_norm, mean, std) -> X
"""

import json
from typing import List, Dict, Tuple, Optional
import numpy as np


def load_json(path: str) -> List[Dict]:
    """Load JSON file and return list of objects."""
    with open(path, 'r') as f:
        data = json.load(f)
    return data


def extract_features(
    data: List[Dict],
    feature_keys: Optional[List[str]] = None
) -> np.ndarray:
    """Extract feature matrix X from data."""
    if feature_keys is None:
        # Infer feature keys: any key not starting with 'output_'
        sample_keys = set(data[0].keys())
        feature_keys = sorted([k for k in sample_keys if not k.startswith('output_')])
    X = np.array([[float(obj[k]) for k in feature_keys] for obj in data], dtype=np.float32)
    return X


def extract_outputs(data: List[Dict]) -> np.ndarray:
    """Extract output matrix y from data (keys: output_1, output_2, ...)."""
    sample_keys = set(data[0].keys())
    output_keys = sorted([k for k in sample_keys if k.startswith('output_')])
    y = np.array([[float(obj[k]) for k in output_keys] for obj in data], dtype=np.float32)
    return y


def validate_data(data: List[Dict]) -> None:
    """Validate that data has required structure and numeric values."""
    if not data:
        raise ValueError("Dataset is empty")
    # Check first object
    if not any(k.startswith('output_') for k in data[0]):
        raise ValueError("No output keys found (must be output_1, output_2, ...)")
    # All values should be convertible to float
    for obj in data:
        for k, v in obj.items():
            try:
                float(v)
            except (TypeError, ValueError):
                raise ValueError(f"Non-numeric value for key {k}: {v}")


def normalize(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize data to zero mean, unit variance."""
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std == 0] = 1.0  # Avoid division by zero
    X_norm = (X - mean) / std
    return X_norm, mean, std


def denormalize(X_norm: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Denormalize data back to original scale."""
    return X_norm * std + mean
