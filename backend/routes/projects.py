"""
projects.py - Project Save/Load API Routes
============================================

Stores projects as JSON files in backend/storage/projects/.
Each project file contains the block layout, connections, and metadata.
"""

from flask import Blueprint, request, jsonify
import json
import os
import time
from pathlib import Path

projects_bp = Blueprint('projects', __name__)

# Project storage directory
PROJECTS_DIR = Path(__file__).parent.parent / "storage" / "projects"
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)


def _get_project_path(project_id: str) -> Path:
    """Get file path for a project. Sanitize ID to prevent directory traversal."""
    safe_id = "".join(c for c in project_id if c.isalnum() or c in "-_")
    return PROJECTS_DIR / f"{safe_id}.json"


@projects_bp.route('/save', methods=['POST'])
def save_project():
    """
    Save a project.
    
    POST /api/projects/save
    Body: {
        "id": "optional - auto-generated if missing",
        "name": "My ML Project",
        "blocks": [...],
        "connections": [...]
    }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        # Generate ID if not provided
        project_id = data.get("id") or f"project_{int(time.time() * 1000)}"
        
        project = {
            "id": project_id,
            "name": data.get("name", "Untitled Project"),
            "blocks": data.get("blocks", []),
            "connections": data.get("connections", []),
            "createdAt": data.get("createdAt") or time.time(),
            "updatedAt": time.time()
        }
        
        # Save to file
        file_path = _get_project_path(project_id)
        with open(file_path, "w") as f:
            json.dump(project, f, indent=2)
        
        return jsonify({
            "status": "success",
            "message": f"💾 Project '{project['name']}' saved!",
            "projectId": project_id
        })
    
    except Exception as e:
        return jsonify({"error": f"Failed to save project: {str(e)}"}), 500


@projects_bp.route('/', methods=['GET'])
def list_projects():
    """
    List all saved projects.
    
    GET /api/projects/
    """
    try:
        projects = []
        
        for file in PROJECTS_DIR.glob("*.json"):
            try:
                with open(file, "r") as f:
                    project = json.load(f)
                    projects.append({
                        "id": project["id"],
                        "name": project["name"],
                        "blockCount": len(project.get("blocks", [])),
                        "connectionCount": len(project.get("connections", [])),
                        "updatedAt": project.get("updatedAt")
                    })
            except (json.JSONDecodeError, KeyError):
                continue
        
        # Sort by last updated
        projects.sort(key=lambda p: p.get("updatedAt", 0), reverse=True)
        
        return jsonify({
            "status": "success",
            "projects": projects
        })
    
    except Exception as e:
        return jsonify({"error": f"Failed to list projects: {str(e)}"}), 500


@projects_bp.route('/<project_id>', methods=['GET'])
def get_project(project_id):
    """
    Load a specific project.
    
    GET /api/projects/<project_id>
    """
    try:
        file_path = _get_project_path(project_id)
        
        if not file_path.exists():
            return jsonify({"error": "Project not found"}), 404
        
        with open(file_path, "r") as f:
            project = json.load(f)
        
        return jsonify({
            "status": "success",
            "project": project
        })
    
    except Exception as e:
        return jsonify({"error": f"Failed to load project: {str(e)}"}), 500


@projects_bp.route('/<project_id>', methods=['DELETE'])
def delete_project(project_id):
    """
    Delete a project.
    
    DELETE /api/projects/<project_id>
    """
    try:
        file_path = _get_project_path(project_id)
        
        if not file_path.exists():
            return jsonify({"error": "Project not found"}), 404
        
        os.remove(file_path)
        
        return jsonify({
            "status": "success",
            "message": f"🗑️ Project deleted"
        })
    
    except Exception as e:
        return jsonify({"error": f"Failed to delete project: {str(e)}"}), 500
