"""
data_utils.py - Data Generation & Preprocessing Utilities
==========================================================

WHAT THIS FILE DOES (for interviews):
- Generates sample datasets for different ML tasks
- Splits data into train/test sets (important to avoid overfitting!)
- Normalizes features to 0-1 range (helps gradient descent converge faster)
- Validates incoming data from the frontend

KEY CONCEPTS:
- Train/Test Split: We NEVER test on training data.
  The model needs unseen data to prove it actually learned patterns,
  not just memorized the training examples.
  
- Normalization: Features on different scales (e.g., age 0-100, salary 0-100000)
  cause gradient descent to zig-zag. Normalizing to 0-1 makes training smoother.

- Data Generation: We create synthetic data so users can immediately experiment
  without needing real datasets.
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Optional


def generate_data(data_type: str = "linear", count: int = 50, 
                  noise: float = 0.3, **kwargs) -> Dict[str, Any]:
    """
    Generate sample datasets for ML experiments.
    
    Args:
        data_type: Type of data - "linear", "classification", "clustering"
        count: Number of data points
        noise: Amount of random noise (0.0 = perfect, 1.0 = very noisy)
        **kwargs: Additional params (e.g., n_clusters for clustering)
    
    Returns:
        Dict with "X" (features), "y" (labels/targets), "metadata"
    
    HOW IT WORKS:
    - Linear: y = 2x + 1 + noise. Perfect for linear regression.
    - Classification: Two groups of points. Perfect for logistic regression/KNN.
    - Clustering: Multiple clusters of points. Perfect for K-Means.
    """
    
    if data_type == "linear":
        # Generate points along a line: y = 2x + 1 + noise
        # This is what linear regression is designed to learn!
        X = np.random.uniform(0, 10, size=(count, 1))
        y = 2 * X[:, 0] + 1 + np.random.normal(0, noise * 3, count)
        
        return {
            "X": X.tolist(),
            "y": y.tolist(),
            "metadata": {
                "type": "linear",
                "true_slope": 2.0,
                "true_intercept": 1.0,
                "features": ["x"],
                "target": "y",
                "count": count
            }
        }
    
    elif data_type == "classification":
        # Generate two clusters of points with different labels
        # Class 0: centered around (2, 2)
        # Class 1: centered around (6, 6)
        # The gap between clusters controls difficulty
        half = count // 2
        
        # Class 0 points
        X0 = np.random.normal(loc=[2, 2], scale=[1 + noise, 1 + noise], size=(half, 2))
        y0 = np.zeros(half, dtype=int)
        
        # Class 1 points
        X1 = np.random.normal(loc=[6, 6], scale=[1 + noise, 1 + noise], size=(count - half, 2))
        y1 = np.ones(count - half, dtype=int)
        
        # Shuffle together
        X = np.vstack([X0, X1])
        y = np.concatenate([y0, y1])
        
        # Random shuffle
        indices = np.random.permutation(count)
        X = X[indices]
        y = y[indices]
        
        return {
            "X": X.tolist(),
            "y": y.tolist(),
            "metadata": {
                "type": "classification",
                "features": ["x1", "x2"],
                "target": "class",
                "n_classes": 2,
                "count": count
            }
        }
    
    elif data_type == "clustering":
        # Generate multiple clusters without labels
        # K-Means will try to discover these clusters!
        n_clusters = kwargs.get("n_clusters", 3)
        
        # Cluster centers spread evenly
        centers = [
            [2, 2], [7, 7], [2, 7], [7, 2], [4.5, 4.5],
            [0, 5], [5, 0], [9, 4], [4, 9], [1, 9]
        ][:n_clusters]
        
        points_per_cluster = count // n_clusters
        X_list = []
        true_labels = []
        
        for i, center in enumerate(centers):
            cluster_points = np.random.normal(
                loc=center, 
                scale=[0.8 + noise * 0.5, 0.8 + noise * 0.5], 
                size=(points_per_cluster, 2)
            )
            X_list.append(cluster_points)
            true_labels.extend([i] * points_per_cluster)
        
        X = np.vstack(X_list)
        
        # Shuffle
        indices = np.random.permutation(len(X))
        X = X[indices]
        true_labels = np.array(true_labels)[indices]
        
        return {
            "X": X.tolist(),
            "y": true_labels.tolist(),  # True labels for evaluation
            "metadata": {
                "type": "clustering",
                "features": ["x1", "x2"],
                "n_clusters": n_clusters,
                "count": len(X)
            }
        }
    
    else:
        raise ValueError(f"Unknown data type: {data_type}. Use 'linear', 'classification', or 'clustering'.")


def split_data(X: List[List[float]], y: List[float], 
               test_ratio: float = 0.2, seed: Optional[int] = None) -> Dict[str, Any]:
    """
    Split data into training and test sets.
    
    WHY WE SPLIT (for interviews):
    If we train AND test on the same data, the model could just memorize
    everything and get 100% accuracy — but fail on new data. 
    This is called OVERFITTING.
    
    By keeping some data hidden during training (the test set), we can 
    measure how well the model GENERALIZES to unseen data.
    
    Args:
        X: Feature matrix (list of lists)
        y: Labels/targets (list)
        test_ratio: Fraction of data for testing (default: 20%)
        seed: Random seed for reproducibility
    
    Returns:
        Dict with X_train, X_test, y_train, y_test, and split info
    """
    
    X_arr = np.array(X)
    y_arr = np.array(y)
    n = len(X_arr)
    
    if seed is not None:
        np.random.seed(seed)
    
    # Create shuffled indices
    indices = np.random.permutation(n)
    
    # Calculate split point
    test_size = max(1, int(n * test_ratio))
    train_size = n - test_size
    
    # Split
    train_idx = indices[:train_size]
    test_idx = indices[train_size:]
    
    return {
        "X_train": X_arr[train_idx].tolist(),
        "X_test": X_arr[test_idx].tolist(),
        "y_train": y_arr[train_idx].tolist(),
        "y_test": y_arr[test_idx].tolist(),
        "info": {
            "total": n,
            "train_size": train_size,
            "test_size": test_size,
            "test_ratio": test_ratio
        }
    }


def normalize_data(X: List[List[float]]) -> Dict[str, Any]:
    """
    Normalize features to 0-1 range using Min-Max scaling.
    
    WHY WE NORMALIZE (for interviews):
    Imagine feature 1 ranges from 0-1 and feature 2 ranges from 0-10000.
    Gradient descent will take tiny steps for feature 2 and huge steps for feature 1,
    causing zig-zagging and slow convergence.
    
    Min-Max scaling: x_new = (x - x_min) / (x_max - x_min)
    This maps every feature to [0, 1].
    
    Args:
        X: Feature matrix
    
    Returns:
        Dict with normalized X and the min/max values (needed to unnormalize later!)
    """
    
    X_arr = np.array(X, dtype=float)
    
    # Calculate min and max for each feature (column)
    x_min = X_arr.min(axis=0)
    x_max = X_arr.max(axis=0)
    
    # Avoid division by zero (if a feature is constant)
    ranges = x_max - x_min
    ranges[ranges == 0] = 1.0
    
    # Normalize
    X_normalized = (X_arr - x_min) / ranges
    
    return {
        "X": X_normalized.tolist(),
        "min": x_min.tolist(),
        "max": x_max.tolist(),
        "ranges": ranges.tolist()
    }


def validate_data(X: Any, y: Any = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Validate and convert incoming data to numpy arrays.
    Raises ValueError with helpful messages if data is invalid.
    """
    
    if X is None or (isinstance(X, list) and len(X) == 0):
        raise ValueError("No feature data (X) provided. Add a 'Load Dataset' block first.")
    
    X_arr = np.array(X, dtype=float)
    
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    
    if len(X_arr) < 2:
        raise ValueError("Need at least 2 data points. Increase the dataset size.")
    
    if np.any(np.isnan(X_arr)) or np.any(np.isinf(X_arr)):
        raise ValueError("Data contains NaN or infinite values. Check your dataset.")
    
    y_arr = None
    if y is not None:
        y_arr = np.array(y, dtype=float)
        if len(y_arr) != len(X_arr):
            raise ValueError(
                f"Feature count ({len(X_arr)}) doesn't match label count ({len(y_arr)}). "
                "Make sure X and y have the same number of samples."
            )
    
    return X_arr, y_arr
