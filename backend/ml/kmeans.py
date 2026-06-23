"""
kmeans.py - K-Means Clustering from Scratch
=============================================

WHAT THIS IS (for interviews):
K-Means is an UNSUPERVISED algorithm — it finds groups in data WITHOUT labels.
You tell it "find K groups" and it figures out where they are.

HOW IT WORKS (Lloyd's Algorithm):
1. Pick K random points as initial cluster centers (centroids)
2. ASSIGN: Each data point joins the nearest centroid
3. UPDATE: Move each centroid to the average of its assigned points
4. Repeat steps 2-3 until centroids stop moving (convergence)

K-MEANS++ INITIALIZATION:
Naive random init can fail badly (e.g., two centroids in the same cluster).
K-Means++ picks centroids that are spread apart:
1. Pick first centroid randomly
2. For each remaining centroid, pick the point that is FARTHEST from 
   existing centroids (with probability proportional to distance²)
This gives much better starting positions.

INERTIA:
Sum of squared distances from each point to its centroid.
Lower inertia = tighter clusters = better.
Used in the "elbow method" to find optimal K.

THE ELBOW METHOD:
Plot inertia vs K. It usually looks like an arm.
The "elbow" (where the curve bends sharply) is the best K.
Adding more clusters beyond the elbow gives diminishing returns.
"""

import numpy as np
from typing import Dict, Any, List, Optional
from .data_utils import validate_data


class KMeansModel:
    """
    K-Means Clustering from scratch with K-Means++ initialization.
    """
    
    def __init__(self):
        self.centroids = None
        self.labels = None
        self.k = None
        self.inertia = None
        self.iteration_history = []
        self.trained = False
    
    def _euclidean_distance(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        Compute Euclidean distance.
        d(a,b) = √(Σ(ai - bi)²)
        """
        return np.sqrt(np.sum((a - b) ** 2, axis=-1))
    
    def _kmeans_plus_plus(self, X: np.ndarray, k: int) -> np.ndarray:
        """
        K-Means++ initialization.
        
        Instead of random centroids (which might overlap),
        this picks centroids that are well-spread across the data.
        
        Algorithm:
        1. Pick first centroid randomly from data points
        2. For each subsequent centroid:
           a. Compute distance from each point to nearest existing centroid
           b. Pick next centroid with probability proportional to distance²
           This ensures centroids are spread apart!
        """
        n_samples = len(X)
        centroids = []
        
        # Step 1: First centroid is random
        idx = np.random.randint(0, n_samples)
        centroids.append(X[idx].copy())
        
        # Step 2: Remaining centroids
        for _ in range(1, k):
            # Compute distances from each point to nearest centroid
            distances = np.full(n_samples, np.inf)
            for centroid in centroids:
                d = self._euclidean_distance(X, centroid)
                distances = np.minimum(distances, d)
            
            # Square distances for probability weights
            weights = distances ** 2
            total = weights.sum()
            
            if total == 0:
                # Edge case: all remaining points are on existing centroids
                idx = np.random.randint(0, n_samples)
            else:
                # Pick with probability proportional to distance²
                probabilities = weights / total
                idx = np.random.choice(n_samples, p=probabilities)
            
            centroids.append(X[idx].copy())
        
        return np.array(centroids)
    
    def _assign_clusters(self, X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """
        Assign each point to the nearest centroid.
        Returns array of cluster labels (0 to k-1).
        """
        # Compute distance from each point to each centroid
        # Shape: (n_samples, k)
        distances = np.array([
            self._euclidean_distance(X, centroid) 
            for centroid in centroids
        ]).T
        
        # Each point belongs to the nearest centroid
        return np.argmin(distances, axis=1)
    
    def _update_centroids(self, X: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
        """
        Move each centroid to the mean of its assigned points.
        
        If a cluster is empty (no points assigned), reinitialize it
        to a random data point to avoid dead clusters.
        """
        new_centroids = []
        for i in range(k):
            cluster_points = X[labels == i]
            if len(cluster_points) == 0:
                # Empty cluster: pick a random point
                new_centroids.append(X[np.random.randint(0, len(X))].copy())
            else:
                # Mean of all points in this cluster
                new_centroids.append(cluster_points.mean(axis=0))
        return np.array(new_centroids)
    
    def _compute_inertia(self, X: np.ndarray, labels: np.ndarray, 
                          centroids: np.ndarray) -> float:
        """
        Inertia = sum of squared distances from each point to its centroid.
        Lower = tighter clusters = better.
        """
        total = 0.0
        for i in range(len(centroids)):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                total += np.sum(self._euclidean_distance(cluster_points, centroids[i]) ** 2)
        return float(total)
    
    def train(self, X: List[List[float]], y: List[float] = None,
              k: int = 3, max_iterations: int = 100, 
              tolerance: float = 1e-4, **kwargs) -> Dict[str, Any]:
        """
        Run K-Means clustering.
        
        Note: y is IGNORED (unsupervised learning — no labels needed).
        We accept y in the signature so the pipeline can pass it uniformly.
        
        Args:
            X: Feature data
            k: Number of clusters to find
            max_iterations: Max iterations before stopping
            tolerance: Stop if centroids move less than this amount
        """
        
        X_arr, _ = validate_data(X)
        n_samples, n_features = X_arr.shape
        self.k = min(k, n_samples)  # Can't have more clusters than points
        
        # Initialize centroids with K-Means++
        self.centroids = self._kmeans_plus_plus(X_arr, self.k)
        self.iteration_history = []
        
        for iteration in range(max_iterations):
            # Step 1: Assign points to nearest centroid
            self.labels = self._assign_clusters(X_arr, self.centroids)
            
            # Step 2: Update centroids
            new_centroids = self._update_centroids(X_arr, self.labels, self.k)
            
            # Compute inertia
            self.inertia = self._compute_inertia(X_arr, self.labels, new_centroids)
            
            self.iteration_history.append({
                "iteration": iteration,
                "inertia": self.inertia,
                "centroids": new_centroids.tolist()
            })
            
            # Check convergence: did centroids move?
            centroid_shift = np.max(np.abs(new_centroids - self.centroids))
            self.centroids = new_centroids
            
            if centroid_shift < tolerance:
                break
        
        self.trained = True
        
        # Count points per cluster
        cluster_sizes = [int(np.sum(self.labels == i)) for i in range(self.k)]
        
        return {
            "centroids": self.centroids.tolist(),
            "labels": self.labels.tolist(),
            "inertia": self.inertia,
            "iterations": len(self.iteration_history),
            "cluster_sizes": cluster_sizes,
            "k": self.k,
            "converged": centroid_shift < tolerance,
            "iteration_history": self.iteration_history
        }
    
    def predict(self, X: List[List[float]]) -> Dict[str, Any]:
        """Assign new points to nearest cluster."""
        if not self.trained:
            raise ValueError("Model not trained yet!")
        
        X_arr, _ = validate_data(X)
        labels = self._assign_clusters(X_arr, self.centroids)
        
        return {
            "predictions": labels.tolist(),
            "centroids": self.centroids.tolist()
        }
    
    def evaluate(self, X: List[List[float]], y: List[float] = None) -> Dict[str, Any]:
        """
        Evaluate clustering quality.
        
        Since clustering is unsupervised, we use internal metrics:
        - Inertia: within-cluster sum of squared distances
        - Silhouette-like score (simplified)
        """
        if not self.trained:
            raise ValueError("Model not trained yet!")
        
        X_arr, _ = validate_data(X)
        labels = self._assign_clusters(X_arr, self.centroids)
        inertia = self._compute_inertia(X_arr, labels, self.centroids)
        
        cluster_sizes = [int(np.sum(labels == i)) for i in range(self.k)]
        
        return {
            "inertia": inertia,
            "k": self.k,
            "cluster_sizes": cluster_sizes,
            "labels": labels.tolist(),
            "centroids": self.centroids.tolist(),
            "model_type": "kmeans"
        }
    
    def get_state(self) -> Dict[str, Any]:
        return {
            "type": "kmeans",
            "centroids": self.centroids.tolist() if self.centroids is not None else None,
            "k": self.k,
            "trained": self.trained,
            "inertia": self.inertia
        }
    
    def load_state(self, state: Dict[str, Any]):
        self.centroids = np.array(state["centroids"]) if state["centroids"] else None
        self.k = state["k"]
        self.trained = state["trained"]
        self.inertia = state.get("inertia")
