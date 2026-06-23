"""
app.py - ML Playground Backend Server
=======================================

Main Flask application that serves the ML playground API.

ARCHITECTURE (for interviews):
- Flask is a micro web framework for Python
- Each route module (pipeline, data, projects, models) is a Blueprint
- Blueprints let you organize routes into separate files
- CORS allows the frontend (localhost:3000) to make requests to this server (localhost:5000)

HOW TO RUN:
  cd backend
  python -m venv venv
  venv\\Scripts\\activate   (Windows)
  pip install -r requirements.txt
  python app.py

The server starts on http://localhost:5000

API ENDPOINTS:
  POST /api/pipeline/execute     - Execute a block pipeline (THE MAIN ONE)
  POST /api/data/generate        - Generate sample datasets
  POST /api/data/split           - Split data into train/test
  POST /api/data/normalize       - Normalize features
  GET  /api/data/datasets        - List available dataset types
  POST /api/projects/save        - Save project
  GET  /api/projects/            - List projects
  GET  /api/projects/<id>        - Load project
  DELETE /api/projects/<id>      - Delete project
  POST /api/models/save          - Save trained model
  GET  /api/models/              - List models
  GET  /api/models/<id>          - Load model
  DELETE /api/models/<id>        - Delete model
  GET  /api/health               - Health check
"""

from flask import Flask, jsonify
from flask_cors import CORS
from pathlib import Path

# Import route blueprints
from routes.pipeline import pipeline_bp
from routes.data import data_bp
from routes.projects import projects_bp
from routes.models import models_bp


def create_app():
    """Application factory pattern — creates and configures the Flask app."""
    
    app = Flask(__name__)
    
    # Enable CORS for frontend
    # This allows the Next.js frontend (localhost:3000) to make API requests
    # Without CORS, the browser would block all cross-origin requests
    CORS(app, origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",  # In case port 3000 is busy
    ])
    
    # Register route blueprints with URL prefixes
    app.register_blueprint(pipeline_bp, url_prefix='/api/pipeline')
    app.register_blueprint(data_bp, url_prefix='/api/data')
    app.register_blueprint(projects_bp, url_prefix='/api/projects')
    app.register_blueprint(models_bp, url_prefix='/api/models')
    
    # Ensure storage directories exist
    storage_dir = Path(__file__).parent / "storage"
    (storage_dir / "projects").mkdir(parents=True, exist_ok=True)
    (storage_dir / "models").mkdir(parents=True, exist_ok=True)
    
    # Also create the data/models directory at project root
    data_models_dir = Path(__file__).parent.parent / "data" / "models"
    data_models_dir.mkdir(parents=True, exist_ok=True)
    
    # Health check endpoint
    @app.route('/api/health', methods=['GET'])
    def health_check():
        return jsonify({
            "status": "healthy",
            "message": "🧠 ML Playground backend is running!",
            "version": "1.0.0",
            "endpoints": {
                "pipeline": "/api/pipeline/execute",
                "data": "/api/data/generate",
                "projects": "/api/projects/",
                "models": "/api/models/"
            }
        })
    
    # Global error handlers
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Endpoint not found"}), 404
    
    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error"}), 500
    
    return app


# Run the server
if __name__ == '__main__':
    app = create_app()
    
    print("=" * 50)
    print("🧠 ML Playground Backend")
    print("=" * 50)
    print(f"  Server:   http://localhost:5000")
    print(f"  Health:   http://localhost:5000/api/health")
    print(f"  Pipeline: POST http://localhost:5000/api/pipeline/execute")
    print("=" * 50)
    print()
    
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True  # Auto-reloads on file changes during development
    )
