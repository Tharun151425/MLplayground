"""
knn.py - K-Nearest Neighbors from Scratch
==========================================

WHAT THIS IS (for interviews):
KNN is the simplest ML algorithm — it literally just remembers all training data
and makes predictions by looking at similar examples.

"Show me your 5 closest neighbors, and I'll tell you what you are."

HOW IT WORKS:
1. Store all training data (no actual "training" happens — it's a LAZY learner)
2. To predict for a new point:
   a. Calculate distance from new point to ALL training points
   b. Find the K closest training points (K nearest neighbors)
   c. Those K neighbors vote: majority class wins
3. That's it! No weights, no gradients, no math.

PROS:
- Dead simple to understand and implement
- No training time
- Works well for small datasets
- Non-linear decision boundaries (unlike logistic regression)

CONS:
- Slow for large datasets (must check every point for each prediction)
- Memory-heavy (stores all training data)
- Sensitive to irrelevant features
- Sensitive to the value of K:
  - K too small → noisy, overfitting
  - K too large → oversmoothing, underfitting
  - Good rule of thumb: K = √(n_samples), and always use odd K to avoid ties

DISTANCE METRICS:
- Euclidean: √(Σ(a-b)²) — most common, works well for continuous features
- Manhattan: Σ|a-b| — good when features represent grid-based movement
"""

import numpy as np
from typing import Dict, Any, List
from .data_utils import validate_data


class KNNModel:
    """
    K-Nearest Neighbors classifier.
    
    The "lazy learner" — doesn't build a model, just memorizes data.
    Prediction is done by majority vote of K nearest training points.
    """
    
    def __init__(self):
        self.X_train = None
        self.y_train = None
        self.k = 5
        self.trained = False
    
    def _euclidean_distances(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """
        Compute pairwise Euclidean distances between two sets of points.
        
        Returns matrix of shape (n1, n2) where entry [i,j] is the distance
        between X1[i] and X2[j].
        
        Uses the expansion: ||a-b||² = ||a||² + ||b||² - 2*a·b
        This is faster than computing differences directly for large datasets.
        """
        # ||a||² for each point in X1
        X1_sq = np.sum(X1 ** 2, axis=1, keepdims=True)
        # ||b||² for each point in X2  
        X2_sq = np.sum(X2 ** 2, axis=1, keepdims=True)
        # -2 * a · b
        cross = X1 @ X2.T
        
        # ||a-b||² = ||a||² + ||b||² - 2*a·b
        distances_sq = X1_sq + X2_sq.T - 2 * cross
        
        # Clip to avoid negative values from floating point errors
        distances_sq = np.clip(distances_sq, 0, None)
        
        return np.sqrt(distances_sq)
    
    def train(self, X: List[List[float]], y: List[float],
              k: int = 5, **kwargs) -> Dict[str, Any]:
        """
        "Train" KNN — which really just means store the data.
        
        The actual computation happens at prediction time.
        This is why KNN is called a "lazy learner"!
        """
        
        X_arr, y_arr = validate_data(X, y)
        
        self.X_train = X_arr
        self.y_train = y_arr
        self.k = min(k, len(X_arr))  # K can't exceed number of training points
        self.trained = True
        
        # Get class info
        unique_classes = np.unique(y_arr).tolist()
        
        return {
            "k": self.k,
            "n_training_samples": len(X_arr),
            "n_features": X_arr.shape[1],
            "classes": unique_classes,
            "message": f"KNN ready with {len(X_arr)} stored training samples. K={self.k}."
        }
    
    def predict(self, X: List[List[float]]) -> Dict[str, Any]:
        """
        Predict class for new points using majority vote.
        
        For each new point:
        1. Compute distance to ALL training points
        2. Find K nearest neighbors
        3. Count which class appears most among those K neighbors
        4. Assign that class as the prediction
        """
        if not self.trained:
            raise ValueError("Model not trained yet!")
        
        X_arr, _ = validate_data(X)
        
        # Compute distances from each test point to all training points
        distances = self._euclidean_distances(X_arr, self.X_train)
        
        predictions = []
        neighbor_info = []
        
        for i in range(len(X_arr)):
            # Get indices of K nearest neighbors
            k_indices = np.argsort(distances[i])[:self.k]
            
            # Get labels of K nearest neighbors
            k_labels = self.y_train[k_indices]
            
            # Majority vote
            unique, counts = np.unique(k_labels, return_counts=True)
            prediction = unique[np.argmax(counts)]
            predictions.append(int(prediction))
            
            # Store neighbor info for transparency
            neighbor_info.append({
                "distances": distances[i][k_indices].tolist(),
                "labels": k_labels.tolist()
            })
        
        return {
            "predictions": predictions,
            "neighbor_info": neighbor_info[:10],  # Limit to first 10 for response size
            "k": self.k
        }
    
    def evaluate(self, X: List[List[float]], y: List[float]) -> Dict[str, Any]:
        """
        Evaluate KNN accuracy on test data.
        """
        if not self.trained:
            raise ValueError("Model not trained yet!")
        
        X_arr, y_arr = validate_data(X, y)
        
        result = self.predict(X_arr.tolist())
        predictions = np.array(result["predictions"])
        
        accuracy = float(np.mean(predictions == y_arr))
        
        # Per-class accuracy
        unique_classes = np.unique(y_arr)
        class_accuracy = {}
        for cls in unique_classes:
            mask = y_arr == cls
            class_accuracy[str(int(cls))] = float(np.mean(predictions[mask] == cls))
        
        return {
            "accuracy": accuracy,
            "k": self.k,
            "predictions": predictions.tolist(),
            "actuals": y_arr.tolist(),
            "class_accuracy": class_accuracy,
            "model_type": "knn"
        }
    
    def get_state(self) -> Dict[str, Any]:
        return {
            "type": "knn",
            "X_train": self.X_train.tolist() if self.X_train is not None else None,
            "y_train": self.y_train.tolist() if self.y_train is not None else None,
            "k": self.k,
            "trained": self.trained
        }
    
    def load_state(self, state: Dict[str, Any]):
        self.X_train = np.array(state["X_train"]) if state["X_train"] else None
        self.y_train = np.array(state["y_train"]) if state["y_train"] else None
        self.k = state["k"]
        self.trained = state["trained"]
