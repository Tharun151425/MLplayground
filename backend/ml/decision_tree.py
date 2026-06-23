"""
decision_tree.py - Decision Tree Classifier from Scratch
========================================================

WHAT THIS IS (for interviews):
A Decision Tree makes decisions by asking a series of yes/no questions.
Like a game of 20 questions: "Is the temperature > 25°C?" → "Is it raining?" → "Wear sunscreen!"

HOW IT WORKS (CART Algorithm - Classification And Regression Trees):
1. Look at all features and all possible split points
2. Find the BEST question to ask (the split that separates classes most cleanly)
3. Split the data into two groups based on the answer
4. Repeat for each group until:
   - All points in a group have the same class (pure node), OR
   - We've reached the maximum depth

FINDING THE BEST SPLIT - Gini Impurity:
Gini measures how "mixed" a group is:
  Gini = 1 - Σ(pi²)  where pi is the proportion of class i

- Gini = 0.0: Perfectly pure (all one class) - best!
- Gini = 0.5: Maximum impurity (50/50 mix for binary) - worst!

We pick the split that creates the BIGGEST decrease in Gini.
This decrease is called INFORMATION GAIN.

EXAMPLE:
Data: [dog, dog, cat, cat]  → Gini = 1 - (0.5² + 0.5²) = 0.5 (messy!)
Split on "barks?":
  Left (yes):  [dog, dog]  → Gini = 1 - (1.0²) = 0.0 (pure!)
  Right (no): [cat, cat]   → Gini = 1 - (1.0²) = 0.0 (pure!)
  Weighted Gini = 0.0  → Great split!

MAX DEPTH:
Controls how deep the tree can grow.
- Deep trees → memorize training data (overfitting)
- Shallow trees → too simple to capture patterns (underfitting)
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from .data_utils import validate_data


class TreeNode:
    """A single node in the decision tree."""
    
    def __init__(self, feature_idx: int = None, threshold: float = None,
                 left=None, right=None, prediction: int = None,
                 gini: float = None, n_samples: int = 0):
        self.feature_idx = feature_idx    # Which feature to split on
        self.threshold = threshold        # Split threshold: if feature <= threshold → go left
        self.left = left                  # Left subtree (feature <= threshold)
        self.right = right                # Right subtree (feature > threshold)
        self.prediction = prediction      # Class prediction (for leaf nodes)
        self.gini = gini                  # Gini impurity at this node
        self.n_samples = n_samples        # Number of samples at this node
    
    def is_leaf(self) -> bool:
        return self.prediction is not None
    
    def to_dict(self) -> Dict:
        """Convert tree to dictionary for JSON serialization."""
        if self.is_leaf():
            return {
                "type": "leaf",
                "prediction": int(self.prediction),
                "gini": self.gini,
                "n_samples": self.n_samples
            }
        return {
            "type": "split",
            "feature_idx": self.feature_idx,
            "threshold": float(self.threshold),
            "gini": self.gini,
            "n_samples": self.n_samples,
            "left": self.left.to_dict() if self.left else None,
            "right": self.right.to_dict() if self.right else None
        }


class DecisionTreeModel:
    """
    Decision Tree Classifier built from scratch using CART algorithm.
    """
    
    def __init__(self):
        self.root = None
        self.max_depth = None
        self.n_features = None
        self.classes = None
        self.trained = False
        self.feature_importance = None
    
    def _gini_impurity(self, y: np.ndarray) -> float:
        """
        Gini Impurity: measures how "mixed" or "impure" a group is.
        
        Gini = 1 - Σ(pi²)
        
        - If all same class: Gini = 1 - 1² = 0 (perfectly pure)
        - If equal split (binary): Gini = 1 - (0.5² + 0.5²) = 0.5 (maximally impure)
        """
        if len(y) == 0:
            return 0.0
        
        _, counts = np.unique(y, return_counts=True)
        proportions = counts / len(y)
        
        return float(1.0 - np.sum(proportions ** 2))
    
    def _information_gain(self, y: np.ndarray, y_left: np.ndarray, 
                           y_right: np.ndarray) -> float:
        """
        Information Gain = Parent Gini - Weighted Children Gini
        
        Higher gain = better split (we reduced impurity more).
        """
        parent_gini = self._gini_impurity(y)
        n = len(y)
        n_left = len(y_left)
        n_right = len(y_right)
        
        if n_left == 0 or n_right == 0:
            return 0.0
        
        weighted_child_gini = (n_left / n) * self._gini_impurity(y_left) + \
                              (n_right / n) * self._gini_impurity(y_right)
        
        return parent_gini - weighted_child_gini
    
    def _find_best_split(self, X: np.ndarray, y: np.ndarray) -> Tuple[Optional[int], Optional[float], float]:
        """
        Find the best feature and threshold to split on.
        
        Tries every feature and every possible threshold,
        picks the one with highest information gain.
        
        Returns: (best_feature_idx, best_threshold, best_gain)
        """
        best_gain = 0.0
        best_feature = None
        best_threshold = None
        
        n_samples, n_features = X.shape
        
        for feature_idx in range(n_features):
            # Get sorted unique values for this feature
            thresholds = np.unique(X[:, feature_idx])
            
            # Try splitting at midpoints between consecutive values
            for i in range(len(thresholds) - 1):
                threshold = (thresholds[i] + thresholds[i + 1]) / 2
                
                # Split data
                left_mask = X[:, feature_idx] <= threshold
                right_mask = ~left_mask
                
                y_left = y[left_mask]
                y_right = y[right_mask]
                
                # Calculate information gain
                gain = self._information_gain(y, y_left, y_right)
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_gain
    
    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> TreeNode:
        """
        Recursively build the decision tree.
        
        Stop conditions (create a leaf):
        1. Max depth reached → prevent overfitting
        2. All samples are same class → nothing to split
        3. Only 1 sample left → can't split further
        4. No good split found → no improvement possible
        """
        n_samples = len(y)
        gini = self._gini_impurity(y)
        
        # Majority class at this node
        unique_classes, counts = np.unique(y, return_counts=True)
        majority_class = unique_classes[np.argmax(counts)]
        
        # Stop conditions
        if (depth >= self.max_depth or  # Max depth reached
            len(unique_classes) == 1 or  # Pure node
            n_samples < 2):             # Too few samples
            return TreeNode(prediction=int(majority_class), gini=gini, n_samples=n_samples)
        
        # Find best split
        feature_idx, threshold, gain = self._find_best_split(X, y)
        
        if feature_idx is None or gain == 0:
            # No good split found
            return TreeNode(prediction=int(majority_class), gini=gini, n_samples=n_samples)
        
        # Track feature importance
        self.feature_importance[feature_idx] += gain * n_samples
        
        # Split data
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask
        
        # Recursively build subtrees
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        
        return TreeNode(
            feature_idx=feature_idx,
            threshold=threshold,
            left=left_child,
            right=right_child,
            gini=gini,
            n_samples=n_samples
        )
    
    def train(self, X: List[List[float]], y: List[float],
              max_depth: int = 5, **kwargs) -> Dict[str, Any]:
        """
        Build the decision tree.
        
        Args:
            X: Feature data
            y: Class labels
            max_depth: Maximum tree depth (controls complexity vs accuracy)
        """
        
        X_arr, y_arr = validate_data(X, y)
        self.n_features = X_arr.shape[1]
        self.classes = np.unique(y_arr).tolist()
        self.max_depth = max_depth
        self.feature_importance = np.zeros(self.n_features)
        
        # Build the tree recursively
        self.root = self._build_tree(X_arr, y_arr)
        self.trained = True
        
        # Normalize feature importance
        total = self.feature_importance.sum()
        if total > 0:
            self.feature_importance = self.feature_importance / total
        
        # Count tree stats
        def count_nodes(node):
            if node is None:
                return 0, 0
            if node.is_leaf():
                return 1, 0
            left_leaves, left_splits = count_nodes(node.left)
            right_leaves, right_splits = count_nodes(node.right)
            return left_leaves + right_leaves, left_splits + right_splits + 1
        
        n_leaves, n_splits = count_nodes(self.root)
        
        # Training accuracy
        predictions = self._predict_array(X_arr)
        train_accuracy = float(np.mean(predictions == y_arr))
        
        return {
            "max_depth": max_depth,
            "n_leaves": n_leaves,
            "n_splits": n_splits,
            "classes": [int(c) for c in self.classes],
            "feature_importance": self.feature_importance.tolist(),
            "training_accuracy": train_accuracy,
            "tree_structure": self.root.to_dict()
        }
    
    def _predict_one(self, x: np.ndarray, node: TreeNode) -> int:
        """Predict class for a single sample by traversing the tree."""
        if node.is_leaf():
            return node.prediction
        
        if x[node.feature_idx] <= node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)
    
    def _predict_array(self, X: np.ndarray) -> np.ndarray:
        """Predict for multiple samples."""
        return np.array([self._predict_one(x, self.root) for x in X])
    
    def predict(self, X: List[List[float]]) -> Dict[str, Any]:
        """Predict classes for new data."""
        if not self.trained:
            raise ValueError("Model not trained yet!")
        
        X_arr, _ = validate_data(X)
        predictions = self._predict_array(X_arr)
        
        return {
            "predictions": predictions.tolist()
        }
    
    def evaluate(self, X: List[List[float]], y: List[float]) -> Dict[str, Any]:
        """Evaluate tree accuracy on test data."""
        if not self.trained:
            raise ValueError("Model not trained yet!")
        
        X_arr, y_arr = validate_data(X, y)
        predictions = self._predict_array(X_arr)
        accuracy = float(np.mean(predictions == y_arr))
        
        return {
            "accuracy": accuracy,
            "predictions": predictions.tolist(),
            "actuals": y_arr.tolist(),
            "feature_importance": self.feature_importance.tolist(),
            "model_type": "decision_tree"
        }
    
    def get_state(self) -> Dict[str, Any]:
        return {
            "type": "decision_tree",
            "tree": self.root.to_dict() if self.root else None,
            "max_depth": self.max_depth,
            "classes": self.classes,
            "feature_importance": self.feature_importance.tolist() if self.feature_importance is not None else None,
            "trained": self.trained
        }
    
    def load_state(self, state: Dict[str, Any]):
        self.max_depth = state["max_depth"]
        self.classes = state["classes"]
        self.trained = state["trained"]
        fi = state.get("feature_importance")
        self.feature_importance = np.array(fi) if fi else None
        # Note: Full tree reconstruction from dict would require additional logic
        # For now, we save the tree structure but re-training is needed after load
