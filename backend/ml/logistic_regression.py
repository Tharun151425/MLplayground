"""
logistic_regression.py - Logistic Regression from Scratch
=========================================================

WHAT THIS IS (for interviews):
Logistic Regression is a CLASSIFICATION algorithm (despite the name).
It predicts probabilities: "What's the chance this belongs to class 1?"

KEY DIFFERENCE from Linear Regression:
- Linear: y = w*x + b  → outputs any number (-∞ to +∞)
- Logistic: y = sigmoid(w*x + b)  → outputs a probability (0 to 1)

THE SIGMOID FUNCTION:
σ(z) = 1 / (1 + e^(-z))
- When z is very positive → σ(z) ≈ 1.0 (confident class 1)
- When z is very negative → σ(z) ≈ 0.0 (confident class 0)
- When z = 0             → σ(z) = 0.5 (50/50 unsure)

LOSS FUNCTION (Binary Cross-Entropy):
L = -[y*log(p) + (1-y)*log(1-p)]
Why not MSE? Because with sigmoid, MSE creates a non-convex loss landscape
with many local minima. BCE is convex — gradient descent always finds the best answer.

DECISION BOUNDARY:
The line where the model is 50% sure (probability = 0.5).
Everything on one side → class 0, other side → class 1.
For 2D: w1*x1 + w2*x2 + b = 0  →  x2 = -(w1*x1 + b) / w2
"""

import numpy as np
from typing import Dict, Any, List
from .data_utils import validate_data


class LogisticRegressionModel:
    """
    Binary Classification using Logistic Regression.
    
    Think of it as Linear Regression + Sigmoid:
    1. Compute z = w*x + b (same as linear regression)
    2. Pass through sigmoid: p = 1/(1+e^(-z))
    3. If p >= 0.5 → class 1, else → class 0
    """
    
    def __init__(self):
        self.weights = None
        self.bias = None
        self.loss_history = []
        self.accuracy_history = []
        self.trained = False
    
    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        """
        Sigmoid activation function.
        
        Maps any real number to (0, 1) — perfect for probabilities!
        
        We clip z to [-500, 500] to avoid numerical overflow in exp().
        """
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))
    
    def train(self, X: List[List[float]], y: List[float],
              learning_rate: float = 0.1, epochs: int = 200) -> Dict[str, Any]:
        """
        Train using gradient descent with Binary Cross-Entropy loss.
        
        STEP BY STEP:
        1. Compute z = X @ weights + bias
        2. Apply sigmoid: predictions = σ(z)
        3. Compute BCE loss
        4. Compute gradients:
           dw = (1/n) * X^T @ (predictions - y)
           db = (1/n) * Σ(predictions - y)
           NOTE: These gradients look simpler than linear regression!
           That's because the sigmoid derivative simplifies beautifully.
        5. Update: weights -= lr * dw, bias -= lr * db
        """
        
        X_arr, y_arr = validate_data(X, y)
        n_samples, n_features = X_arr.shape
        
        # Initialize
        self.weights = np.random.randn(n_features) * 0.01
        self.bias = 0.0
        self.loss_history = []
        self.accuracy_history = []
        
        epsilon = 1e-15  # Small value to prevent log(0)
        
        for epoch in range(epochs):
            # Forward pass
            z = X_arr @ self.weights + self.bias
            predictions = self._sigmoid(z)
            
            # Compute Binary Cross-Entropy loss
            # L = -(1/n) * Σ[y*log(p) + (1-y)*log(1-p)]
            predictions_clipped = np.clip(predictions, epsilon, 1 - epsilon)
            bce_loss = -np.mean(
                y_arr * np.log(predictions_clipped) + 
                (1 - y_arr) * np.log(1 - predictions_clipped)
            )
            self.loss_history.append(float(bce_loss))
            
            # Compute accuracy
            predicted_classes = (predictions >= 0.5).astype(int)
            accuracy = float(np.mean(predicted_classes == y_arr))
            self.accuracy_history.append(accuracy)
            
            # Compute gradients
            errors = predictions - y_arr
            dw = (1 / n_samples) * (X_arr.T @ errors)
            db = (1 / n_samples) * np.sum(errors)
            
            # Update weights
            self.weights -= learning_rate * dw
            self.bias -= learning_rate * db
        
        self.trained = True
        
        # Final metrics
        z_final = X_arr @ self.weights + self.bias
        p_final = self._sigmoid(z_final)
        final_preds = (p_final >= 0.5).astype(int)
        final_accuracy = float(np.mean(final_preds == y_arr))
        
        return {
            "weights": self.weights.tolist(),
            "bias": float(self.bias),
            "loss_history": self.loss_history,
            "accuracy_history": self.accuracy_history,
            "final_loss": self.loss_history[-1] if self.loss_history else 0,
            "final_accuracy": final_accuracy,
            "epochs_trained": epochs,
            "decision_boundary": self._get_decision_boundary()
        }
    
    def predict(self, X: List[List[float]]) -> Dict[str, Any]:
        """
        Predict class labels and probabilities.
        """
        if not self.trained:
            raise ValueError("Model not trained yet!")
        
        X_arr, _ = validate_data(X)
        z = X_arr @ self.weights + self.bias
        probabilities = self._sigmoid(z)
        classes = (probabilities >= 0.5).astype(int)
        
        return {
            "predictions": classes.tolist(),
            "probabilities": probabilities.tolist(),
            "weights": self.weights.tolist(),
            "bias": float(self.bias)
        }
    
    def evaluate(self, X: List[List[float]], y: List[float]) -> Dict[str, Any]:
        """
        Evaluate model accuracy on test data.
        
        Metrics returned:
        - Accuracy: % of correct predictions
        - Precision: Of all predicted positive, how many were actually positive?
        - Recall: Of all actual positives, how many did we catch?
        """
        if not self.trained:
            raise ValueError("Model not trained yet!")
        
        X_arr, y_arr = validate_data(X, y)
        z = X_arr @ self.weights + self.bias
        probabilities = self._sigmoid(z)
        predicted = (probabilities >= 0.5).astype(int)
        
        # Accuracy
        accuracy = float(np.mean(predicted == y_arr))
        
        # Precision and Recall
        true_pos = np.sum((predicted == 1) & (y_arr == 1))
        false_pos = np.sum((predicted == 1) & (y_arr == 0))
        false_neg = np.sum((predicted == 0) & (y_arr == 1))
        
        precision = float(true_pos / (true_pos + false_pos)) if (true_pos + false_pos) > 0 else 0.0
        recall = float(true_pos / (true_pos + false_neg)) if (true_pos + false_neg) > 0 else 0.0
        
        # Confusion matrix
        true_neg = np.sum((predicted == 0) & (y_arr == 0))
        confusion_matrix = [
            [int(true_neg), int(false_pos)],
            [int(false_neg), int(true_pos)]
        ]
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "confusion_matrix": confusion_matrix,
            "predictions": predicted.tolist(),
            "probabilities": probabilities.tolist(),
            "actuals": y_arr.tolist(),
            "model_type": "logistic_regression",
            "decision_boundary": self._get_decision_boundary()
        }
    
    def _get_decision_boundary(self) -> Dict[str, Any]:
        """
        Calculate the decision boundary line for 2D visualization.
        
        The decision boundary is where sigmoid(z) = 0.5, i.e., z = 0.
        For 2D features: w1*x1 + w2*x2 + b = 0
        Solving for x2: x2 = -(w1*x1 + b) / w2
        """
        if self.weights is None or len(self.weights) != 2:
            return None
        
        w1, w2 = self.weights
        if abs(w2) < 1e-10:
            return None
        
        # Return two points defining the line
        x1_range = [-2, 10]
        y1 = -(w1 * x1_range[0] + self.bias) / w2
        y2 = -(w1 * x1_range[1] + self.bias) / w2
        
        return {
            "x1": x1_range[0], "y1": float(y1),
            "x2": x1_range[1], "y2": float(y2)
        }
    
    def get_state(self) -> Dict[str, Any]:
        return {
            "type": "logistic_regression",
            "weights": self.weights.tolist() if self.weights is not None else None,
            "bias": float(self.bias) if self.bias is not None else None,
            "trained": self.trained,
            "loss_history": self.loss_history,
            "accuracy_history": self.accuracy_history
        }
    
    def load_state(self, state: Dict[str, Any]):
        self.weights = np.array(state["weights"]) if state["weights"] else None
        self.bias = state["bias"]
        self.trained = state["trained"]
        self.loss_history = state.get("loss_history", [])
        self.accuracy_history = state.get("accuracy_history", [])
