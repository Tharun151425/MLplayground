"""
data.py - Data API Routes
==========================

Endpoints for generating and managing datasets.
"""

from flask import Blueprint, request, jsonify
from ml.data_utils import generate_data, split_data, normalize_data

data_bp = Blueprint('data', __name__)


@data_bp.route('/generate', methods=['POST'])
def generate():
    """
    Generate a sample dataset.
    
    POST /api/data/generate
    Body: {
        "type": "linear" | "classification" | "clustering",
        "count": 50,
        "noise": 0.3,
        "n_clusters": 3  (only for clustering)
    }
    """
    try:
        body = request.get_json() or {}
        
        data_type = body.get("type", "linear")
        count = int(body.get("count", 50))
        noise = float(body.get("noise", 0.3))
        n_clusters = int(body.get("n_clusters", 3))
        
        result = generate_data(data_type, count, noise, n_clusters=n_clusters)
        
        return jsonify({
            "status": "success",
            "data": result
        })
    
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Failed to generate data: {str(e)}"}), 500


@data_bp.route('/split', methods=['POST'])
def split():
    """
    Split data into train/test sets.
    
    POST /api/data/split
    Body: {
        "X": [[1,2], [3,4], ...],
        "y": [0, 1, ...],
        "test_ratio": 0.2
    }
    """
    try:
        body = request.get_json() or {}
        
        X = body.get("X")
        y = body.get("y")
        test_ratio = float(body.get("test_ratio", 0.2))
        
        if not X or not y:
            return jsonify({"error": "X and y are required"}), 400
        
        result = split_data(X, y, test_ratio)
        
        return jsonify({
            "status": "success",
            "data": result
        })
    
    except Exception as e:
        return jsonify({"error": f"Failed to split data: {str(e)}"}), 500


@data_bp.route('/normalize', methods=['POST'])
def normalize():
    """
    Normalize features to 0-1 range.
    
    POST /api/data/normalize
    Body: {
        "X": [[1,2], [3,4], ...]
    }
    """
    try:
        body = request.get_json() or {}
        
        X = body.get("X")
        if not X:
            return jsonify({"error": "X is required"}), 400
        
        result = normalize_data(X)
        
        return jsonify({
            "status": "success",
            "data": result
        })
    
    except Exception as e:
        return jsonify({"error": f"Failed to normalize data: {str(e)}"}), 500


@data_bp.route('/datasets', methods=['GET'])
def list_datasets():
    """
    List available sample dataset types.
    
    GET /api/data/datasets
    """
    return jsonify({
        "datasets": [
            {
                "id": "linear",
                "name": "Linear Data",
                "description": "Points along a line (y = 2x + 1 + noise). Great for Linear Regression.",
                "suitable_models": ["linear_regression"]
            },
            {
                "id": "classification",
                "name": "Classification Data",
                "description": "Two clusters of labeled points. Great for Logistic Regression, KNN, Decision Tree.",
                "suitable_models": ["logistic_regression", "knn", "decision_tree"]
            },
            {
                "id": "clustering",
                "name": "Clustering Data",
                "description": "Multiple unlabeled clusters. Great for K-Means.",
                "suitable_models": ["kmeans"]
            }
        ]
    })
