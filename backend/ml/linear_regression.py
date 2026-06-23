"""
linear_regression.py - Linear Regression from Scratch
======================================================

WHAT THIS IS (for interviews):
Linear Regression finds the best straight line through data points.
The line is defined by: y = w*x + b
  - w (weight/slope): how steep the line is
  - b (bias/intercept): where the line crosses the y-axis

HOW IT LEARNS (Gradient Descent):
1. Start with random w and b
2. For each data point, calculate prediction: y_pred = w*x + b
3. Calculate error: error = y_pred - y_actual
4. Calculate gradients (which direction to adjust w and b):
   - dw = (2/n) * Σ(error * x)   ← "how much should w change?"
   - db = (2/n) * Σ(error)        ← "how much should b change?"
5. Update: w = w - learning_rate * dw
           b = b - learning_rate * db
6. Repeat for many epochs

LOSS FUNCTION (Mean Squared Error):
MSE = (1/n) * Σ(y_pred - y_actual)²
We square the errors so:
- Positive and negative errors don't cancel out
- Large errors are penalized more than small ones

METRICS:
- MSE: Average squared error (lower = better)
- R² Score: How much variance our model explains (1.0 = perfect, 0.0 = useless)
"""

import numpy as np
from typing import Dict, Any, Optional, List
from .data_utils import validate_data


class LinearRegressionModel:
    """
    Linear Regression implemented from scratch using gradient descent.
    
    This is the most fundamental ML algorithm. If you understand this,
    you understand the core of deep learning too — neural networks are
    just many of these stacked together!
    """
    
    def __init__(self):
        self.w = None       # Weight (slope) — can be a vector for multiple features
        self.b = None       # Bias (intercept)
        self.loss_history = []  # Track loss during training
        self.trained = False
    
    def train(self, X: List[List[float]], y: List[float], 
              learning_rate: float = 0.01, epochs: int = 100) -> Dict[str, Any]:
        """
        Train the model using gradient descent.
        
        STEP BY STEP (for interviews):
        1. Initialize w and b to small random values
        2. Loop for 'epochs' iterations:
           a. Forward pass: predictions = X * w + b
           b. Compute loss: MSE
           c. Compute gradients: dw, db
           d. Update weights: w -= lr * dw, b -= lr * db
        3. Return final model + training history
        
        Args:
            X: Features (n_samples x n_features)
            y: Targets (n_samples,)
            learning_rate: Step size for gradient descent (too big = explodes, too small = slow)
            epochs: Number of training iterations
        
        Returns:
            Dict with final weights, loss history, and metrics
        """
        
        # Validate and convert to numpy arrays
        X_arr, y_arr = validate_data(X, y)
        n_samples, n_features = X_arr.shape
        
        # Step 1: Initialize weights randomly (small values near 0)
        self.w = np.random.randn(n_features) * 0.01
        self.b = 0.0
        self.loss_history = []
        
        # Step 2: Training loop
        for epoch in range(epochs):
            # Forward pass: compute predictions
            # y_pred = X @ w + b  (@ is matrix multiplication)
            y_pred = X_arr @ self.w + self.b
            
            # Compute error for each sample
            errors = y_pred - y_arr
            
            # Compute loss (Mean Squared Error)
            mse = np.mean(errors ** 2)
            self.loss_history.append(float(mse))
            
            # Compute gradients
            # dw = (2/n) * X^T @ errors  — how much each weight contributed to error
            # db = (2/n) * mean(errors)  — how much bias contributed to error
            dw = (2 / n_samples) * (X_arr.T @ errors)
            db = (2 / n_samples) * np.sum(errors)
            
            # Update weights (gradient descent step)
            self.w -= learning_rate * dw
            self.b -= learning_rate * db
        
        self.trained = True
        
        # Compute final metrics
        y_final = X_arr @ self.w + self.b
        r2 = self._r2_score(y_arr, y_final)
        final_mse = float(np.mean((y_final - y_arr) ** 2))
        
        return {
            "weights": self.w.tolist(),
            "bias": float(self.b),
            "loss_history": self.loss_history,
            "final_loss": final_mse,
            "r2_score": r2,
            "epochs_trained": epochs,
            "learning_rate": learning_rate
        }
    
    def predict(self, X: List[List[float]]) -> Dict[str, Any]:
        """
        Make predictions using the trained model.
        
        Simply computes: y = X @ w + b
        
        Returns:
            Dict with predictions array
        """
        
        if not self.trained:
            raise ValueError("Model not trained yet! Add a 'Train Model' block first.")
        
        X_arr, _ = validate_data(X)
        predictions = (X_arr @ self.w + self.b).tolist()
        
        return {
            "predictions": predictions,
            "weights": self.w.tolist(),
            "bias": float(self.b)
        }
    
    def evaluate(self, X: List[List[float]], y: List[float]) -> Dict[str, Any]:
        """
        Evaluate model on test data.
        
        Returns MSE and R² score.
        R² = 1 - (SS_res / SS_tot)
        where SS_res = Σ(y - y_pred)² and SS_tot = Σ(y - y_mean)²
        
        R² = 1.0: Perfect prediction
        R² = 0.0: Model is as good as just guessing the mean
        R² < 0.0: Model is WORSE than guessing the mean
        """
        
        if not self.trained:
            raise ValueError("Model not trained yet!")
        
        X_arr, y_arr = validate_data(X, y)
        y_pred = X_arr @ self.w + self.b
        
        mse = float(np.mean((y_pred - y_arr) ** 2))
        r2 = self._r2_score(y_arr, y_pred)
        
        return {
            "mse": mse,
            "r2_score": r2,
            "predictions": y_pred.tolist(),
            "actuals": y_arr.tolist(),
            "model_type": "linear_regression"
        }
    
    def _r2_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        R² (R-squared) — Coefficient of Determination.
        
        Measures what fraction of the total variance in y is explained by our model.
        
        Formula: R² = 1 - (SS_res / SS_tot)
        - SS_res = Σ(y_actual - y_predicted)²  — residual sum of squares
        - SS_tot = Σ(y_actual - y_mean)²        — total sum of squares
        """
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        
        if ss_tot == 0:
            return 1.0  # Perfect prediction (all targets are the same)
        
        return float(1 - (ss_res / ss_tot))
    
    def get_state(self) -> Dict[str, Any]:
        """Get model state for saving."""
        return {
            "type": "linear_regression",
            "weights": self.w.tolist() if self.w is not None else None,
            "bias": float(self.b) if self.b is not None else None,
            "trained": self.trained,
            "loss_history": self.loss_history
        }
    
    def load_state(self, state: Dict[str, Any]):
        """Load model from saved state."""
        self.w = np.array(state["weights"]) if state["weights"] else None
        self.b = state["bias"]
        self.trained = state["trained"]
        self.loss_history = state.get("loss_history", [])
