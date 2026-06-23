"""
pipeline.py - Block Pipeline Execution Engine
==============================================

THIS IS THE CORE BACKEND ENDPOINT.

When the user clicks "Run" in the frontend playground:
1. Frontend sends the block graph (nodes + connections) as JSON
2. This module:
   a. Receives the graph
   b. Topologically sorts blocks (determines execution order)
   c. Executes each block, passing outputs forward via connections
   d. Returns all results to the frontend

TOPOLOGICAL SORT (for interviews):
Blocks form a Directed Acyclic Graph (DAG). We need to execute them in order
such that every block runs AFTER all blocks it depends on.

Example: Load Data → Split Data → Train Model → Predict
We can't train before loading data, can't predict before training.

Topological sort gives us: [Load Data, Split Data, Train Model, Predict]
This is basically a dependency resolution — same concept used in:
- Package managers (npm, pip)
- Build systems (Make, Gradle)
- Task schedulers
"""

from flask import Blueprint, request, jsonify
import traceback
from collections import deque

from ml.linear_regression import LinearRegressionModel
from ml.logistic_regression import LogisticRegressionModel
from ml.kmeans import KMeansModel
from ml.knn import KNNModel
from ml.decision_tree import DecisionTreeModel
from ml.data_utils import generate_data, split_data, normalize_data

pipeline_bp = Blueprint('pipeline', __name__)


# Maps block definition IDs to their handler functions
# Each handler takes (params, context) and returns updated context
BLOCK_HANDLERS = {}


def register_handler(block_id):
    """Decorator to register a block handler."""
    def decorator(func):
        BLOCK_HANDLERS[block_id] = func
        return func
    return decorator


# =================== DATA BLOCKS ===================

@register_handler("load-dataset")
def handle_load_dataset(params, context):
    """
    Generate sample data for ML experiments.
    
    This is the ENTRY POINT of most pipelines.
    It creates synthetic data that the student can experiment with.
    """
    data_type = params.get("dataType", "linear")
    count = int(params.get("points", 50))
    noise = float(params.get("noise", 0.3))
    n_clusters = int(params.get("clusters", 3))
    
    result = generate_data(data_type, count, noise, n_clusters=n_clusters)
    
    context["X"] = result["X"]
    context["y"] = result["y"]
    context["metadata"] = result["metadata"]
    
    return {
        "status": "success",
        "message": f"📊 Loaded {len(result['X'])} {data_type} data points",
        "data_preview": {
            "first_5_X": result["X"][:5],
            "first_5_y": result["y"][:5],
            "total_points": len(result["X"]),
            "type": data_type
        }
    }


@register_handler("split-data")
def handle_split_data(params, context):
    """
    Split data into train/test sets.
    
    WHY: We need unseen data to test if the model actually learned
    patterns vs just memorizing the training data (overfitting).
    """
    if "X" not in context:
        raise ValueError("No data to split! Add a 'Load Dataset' block first.")
    
    test_ratio = float(params.get("testRatio", 0.2))
    
    result = split_data(context["X"], context["y"], test_ratio)
    
    context["X_train"] = result["X_train"]
    context["X_test"] = result["X_test"]
    context["y_train"] = result["y_train"]
    context["y_test"] = result["y_test"]
    # Keep full X/y for blocks that don't need split
    
    return {
        "status": "success",
        "message": f"✂️ Split: {result['info']['train_size']} train, {result['info']['test_size']} test ({int(test_ratio*100)}% test)",
        "split_info": result["info"]
    }


@register_handler("normalize")
def handle_normalize(params, context):
    """
    Normalize features to 0-1 range.
    
    WHY: Different feature scales cause gradient descent to zig-zag.
    Normalizing makes training faster and more stable.
    """
    if "X" not in context:
        raise ValueError("No data to normalize! Add a 'Load Dataset' block first.")
    
    # Normalize training data
    X_key = "X_train" if "X_train" in context else "X"
    result = normalize_data(context[X_key])
    context[X_key] = result["X"]
    context["norm_params"] = {"min": result["min"], "max": result["max"], "ranges": result["ranges"]}
    
    # Also normalize test data if it exists (using TRAINING min/max!)
    if "X_test" in context:
        import numpy as np
        X_test = np.array(context["X_test"])
        x_min = np.array(result["min"])
        ranges = np.array(result["ranges"])
        context["X_test"] = ((X_test - x_min) / ranges).tolist()
    
    return {
        "status": "success",
        "message": "📏 Normalized features to [0, 1] range",
        "norm_params": context["norm_params"]
    }


# =================== MODEL BLOCKS ===================

@register_handler("linear-regression")
def handle_linear_regression(params, context):
    """Select Linear Regression as the model."""
    context["model"] = LinearRegressionModel()
    context["model_type"] = "linear_regression"
    return {
        "status": "success",
        "message": "🧠 Selected: Linear Regression (y = wx + b)"
    }


@register_handler("logistic-regression")
def handle_logistic_regression(params, context):
    """Select Logistic Regression as the model."""
    context["model"] = LogisticRegressionModel()
    context["model_type"] = "logistic_regression"
    return {
        "status": "success",
        "message": "🧠 Selected: Logistic Regression (binary classification)"
    }


@register_handler("kmeans")
def handle_kmeans(params, context):
    """Select K-Means as the model."""
    context["model"] = KMeansModel()
    context["model_type"] = "kmeans"
    context["model_params"] = {"k": int(params.get("clusters", 3))}
    return {
        "status": "success",
        "message": f"🧠 Selected: K-Means Clustering (k={params.get('clusters', 3)})"
    }


@register_handler("knn")
def handle_knn(params, context):
    """Select KNN as the model."""
    context["model"] = KNNModel()
    context["model_type"] = "knn"
    context["model_params"] = {"k": int(params.get("k", 5))}
    return {
        "status": "success",
        "message": f"🧠 Selected: K-Nearest Neighbors (k={params.get('k', 5)})"
    }


@register_handler("decision-tree")
def handle_decision_tree(params, context):
    """Select Decision Tree as the model."""
    context["model"] = DecisionTreeModel()
    context["model_type"] = "decision_tree"
    context["model_params"] = {"max_depth": int(params.get("maxDepth", 5))}
    return {
        "status": "success",
        "message": f"🧠 Selected: Decision Tree (max_depth={params.get('maxDepth', 5)})"
    }


# =================== TRAINING BLOCK ===================

@register_handler("train-model")
def handle_train_model(params, context):
    """
    Train the selected model on the data.
    
    This is where the actual ML happens!
    The model's train() method runs gradient descent (or equivalent)
    and returns training metrics.
    """
    if "model" not in context:
        raise ValueError("No model selected! Add a model block (e.g., 'Linear Regression') first.")
    
    # Use training data if split exists, otherwise use all data
    X = context.get("X_train", context.get("X"))
    y = context.get("y_train", context.get("y"))
    
    if X is None:
        raise ValueError("No data to train on! Add a 'Load Dataset' block first.")
    
    model = context["model"]
    model_type = context.get("model_type", "unknown")
    
    # Build training kwargs
    train_kwargs = {}
    
    # Common params
    epochs = int(params.get("epochs", 100))
    learning_rate = float(params.get("learningRate", 0.01))
    
    if model_type in ["linear_regression", "logistic_regression"]:
        train_kwargs["epochs"] = epochs
        train_kwargs["learning_rate"] = learning_rate
    elif model_type == "kmeans":
        train_kwargs["k"] = context.get("model_params", {}).get("k", 3)
        train_kwargs["max_iterations"] = epochs
    elif model_type == "knn":
        train_kwargs["k"] = context.get("model_params", {}).get("k", 5)
    elif model_type == "decision_tree":
        train_kwargs["max_depth"] = context.get("model_params", {}).get("max_depth", 5)
    
    # Train!
    result = model.train(X, y, **train_kwargs)
    context["training_result"] = result
    context["model_trained"] = True
    
    # Build response message
    msg_parts = [f"🏋️ Training complete ({model_type})"]
    if "final_loss" in result:
        msg_parts.append(f"Loss: {result['final_loss']:.4f}")
    if "r2_score" in result:
        msg_parts.append(f"R²: {result['r2_score']:.4f}")
    if "final_accuracy" in result:
        msg_parts.append(f"Accuracy: {result['final_accuracy']:.1%}")
    if "training_accuracy" in result:
        msg_parts.append(f"Accuracy: {result['training_accuracy']:.1%}")
    if "inertia" in result:
        msg_parts.append(f"Inertia: {result['inertia']:.2f}")
    if "iterations" in result:
        msg_parts.append(f"Iterations: {result['iterations']}")
    
    return {
        "status": "success",
        "message": " | ".join(msg_parts),
        "training_result": result
    }


# =================== PREDICTION BLOCK ===================

@register_handler("predict")
def handle_predict(params, context):
    """
    Make predictions using the trained model.
    Uses test data if available, otherwise uses all data.
    """
    if "model" not in context or not context.get("model_trained"):
        raise ValueError("Model not trained! Add 'Train Model' block first.")
    
    # Use test data if available
    X = context.get("X_test", context.get("X"))
    
    model = context["model"]
    result = model.predict(X)
    context["predictions"] = result.get("predictions", [])
    
    return {
        "status": "success",
        "message": f"🔮 Made {len(context['predictions'])} predictions",
        "prediction_result": result
    }


# =================== EVALUATE BLOCK ===================

@register_handler("evaluate")
def handle_evaluate(params, context):
    """
    Evaluate the model's performance on test data.
    Returns metrics like accuracy, R², MSE, etc.
    """
    if "model" not in context or not context.get("model_trained"):
        raise ValueError("Model not trained! Add 'Train Model' block first.")
    
    # Use test data if available
    X = context.get("X_test", context.get("X"))
    y = context.get("y_test", context.get("y"))
    
    model = context["model"]
    result = model.evaluate(X, y)
    context["evaluation"] = result
    
    # Build message
    msg_parts = ["📊 Evaluation Results"]
    if "accuracy" in result:
        msg_parts.append(f"Accuracy: {result['accuracy']:.1%}")
    if "r2_score" in result:
        msg_parts.append(f"R²: {result['r2_score']:.4f}")
    if "mse" in result:
        msg_parts.append(f"MSE: {result['mse']:.4f}")
    if "inertia" in result:
        msg_parts.append(f"Inertia: {result['inertia']:.2f}")
    if "precision" in result:
        msg_parts.append(f"Precision: {result['precision']:.1%}")
    if "recall" in result:
        msg_parts.append(f"Recall: {result['recall']:.1%}")
    
    return {
        "status": "success",
        "message": " | ".join(msg_parts),
        "evaluation_result": result
    }


# =================== PIPELINE EXECUTION ===================

def topological_sort(blocks, connections):
    """
    Topological sort of block graph using Kahn's algorithm (BFS-based).
    
    FOR INTERVIEWS:
    1. Build adjacency list + in-degree count from connections
    2. Start with all nodes that have in-degree 0 (no dependencies)
    3. Process each node, reduce in-degree of neighbors
    4. If a neighbor reaches in-degree 0, add to queue
    5. If all nodes processed → valid DAG
    6. If some nodes left → there's a cycle (error!)
    
    Time: O(V + E) where V = blocks, E = connections
    """
    # Build adjacency list and in-degree map
    block_map = {b["id"]: b for b in blocks}
    adj = {b["id"]: [] for b in blocks}
    in_degree = {b["id"]: 0 for b in blocks}
    
    for conn in connections:
        from_id = conn["fromBlockId"]
        to_id = conn["toBlockId"]
        if from_id in adj and to_id in in_degree:
            adj[from_id].append(to_id)
            in_degree[to_id] += 1
    
    # Start with nodes that have no incoming connections
    queue = deque([bid for bid, deg in in_degree.items() if deg == 0])
    sorted_order = []
    
    while queue:
        current = queue.popleft()
        sorted_order.append(current)
        
        for neighbor in adj[current]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)
    
    # Check for cycles
    if len(sorted_order) != len(blocks):
        raise ValueError("Pipeline has a cycle! Blocks can't depend on each other in a loop.")
    
    return sorted_order


@pipeline_bp.route('/execute', methods=['POST'])
def execute_pipeline():
    """
    Execute a block pipeline.
    
    Expected request body:
    {
        "blocks": [
            {
                "id": "block_123",
                "definitionId": "load-dataset",
                "params": {"dataType": "linear", "points": 50}
            },
            ...
        ],
        "connections": [
            {
                "id": "conn_1",
                "fromBlockId": "block_123",
                "toBlockId": "block_456",
                "fromSide": "right",
                "toSide": "left"
            },
            ...
        ]
    }
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        blocks = data.get("blocks", [])
        connections = data.get("connections", [])
        
        if not blocks:
            return jsonify({"error": "No blocks in pipeline"}), 400
        
        # Topological sort to get execution order
        execution_order = topological_sort(blocks, connections)
        
        # Create block lookup
        block_map = {b["id"]: b for b in blocks}
        
        # Shared context — data flows through blocks via this dict
        context = {}
        
        # Execute each block in order
        results = []
        for block_id in execution_order:
            block = block_map[block_id]
            def_id = block["definitionId"]
            params = block.get("params", {})
            
            handler = BLOCK_HANDLERS.get(def_id)
            if handler is None:
                results.append({
                    "blockId": block_id,
                    "definitionId": def_id,
                    "status": "skipped",
                    "message": f"⚠️ No handler for block '{def_id}'"
                })
                continue
            
            try:
                result = handler(params, context)
                results.append({
                    "blockId": block_id,
                    "definitionId": def_id,
                    **result
                })
            except Exception as e:
                results.append({
                    "blockId": block_id,
                    "definitionId": def_id,
                    "status": "error",
                    "message": f"❌ Error in '{def_id}': {str(e)}"
                })
                # Don't stop entire pipeline on one block error
                # But do log it for debugging
                print(f"Block error ({def_id}): {traceback.format_exc()}")
        
        return jsonify({
            "status": "success",
            "results": results,
            "executionOrder": execution_order,
            "summary": {
                "totalBlocks": len(blocks),
                "executedBlocks": len(results),
                "hasModel": context.get("model_trained", False),
                "modelType": context.get("model_type"),
            }
        })
    
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(f"Pipeline error: {traceback.format_exc()}")
        return jsonify({"error": f"Pipeline execution failed: {str(e)}"}), 500
