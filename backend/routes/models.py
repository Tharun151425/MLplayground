"""
models.py - Trained Model Management API Routes
=================================================

Stores and manages trained ML models.
Models are saved as JSON files in backend/storage/models/.
"""

from flask import Blueprint, request, jsonify
import json
import os
import time
from pathlib import Path

models_bp = Blueprint('models', __name__)

# Model storage directory
MODELS_DIR = Path(__file__).parent.parent / "storage" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def _get_model_path(model_id: str) -> Path:
    safe_id = "".join(c for c in model_id if c.isalnum() or c in "-_")
    return MODELS_DIR / f"{safe_id}.json"


@models_bp.route('/save', methods=['POST'])
def save_model():
    """
    Save a trained model.
    
    POST /api/models/save
    Body: {
        "id": "optional",
        "name": "My Linear Model",
        "type": "linear_regression",
        "state": { ... model weights and params ... },
        "metrics": { ... training metrics ... }
    }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        model_id = data.get("id") or f"model_{int(time.time() * 1000)}"
        
        model_data = {
            "id": model_id,
            "name": data.get("name", "Untitled Model"),
            "type": data.get("type", "unknown"),
            "state": data.get("state", {}),
            "metrics": data.get("metrics", {}),
            "createdAt": time.time()
        }
        
        file_path = _get_model_path(model_id)
        with open(file_path, "w") as f:
            json.dump(model_data, f, indent=2)
        
        return jsonify({
            "status": "success",
            "message": f"💾 Model '{model_data['name']}' saved!",
            "modelId": model_id
        })
    
    except Exception as e:
        return jsonify({"error": f"Failed to save model: {str(e)}"}), 500


@models_bp.route('/', methods=['GET'])
def list_models():
    """List all saved models."""
    try:
        models = []
        for file in MODELS_DIR.glob("*.json"):
            try:
                with open(file, "r") as f:
                    model = json.load(f)
                    models.append({
                        "id": model["id"],
                        "name": model["name"],
                        "type": model["type"],
                        "createdAt": model.get("createdAt")
                    })
            except (json.JSONDecodeError, KeyError):
                continue
        
        models.sort(key=lambda m: m.get("createdAt", 0), reverse=True)
        
        return jsonify({"status": "success", "models": models})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@models_bp.route('/<model_id>', methods=['GET'])
def get_model(model_id):
    """Load a specific model."""
    try:
        file_path = _get_model_path(model_id)
        if not file_path.exists():
            return jsonify({"error": "Model not found"}), 404
        
        with open(file_path, "r") as f:
            model = json.load(f)
        
        return jsonify({"status": "success", "model": model})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@models_bp.route('/<model_id>', methods=['DELETE'])
def delete_model(model_id):
    """Delete a model."""
    try:
        file_path = _get_model_path(model_id)
        if not file_path.exists():
            return jsonify({"error": "Model not found"}), 404
        
        os.remove(file_path)
        return jsonify({"status": "success", "message": "🗑️ Model deleted"})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500
