import math
from typing import Dict, List, Any, Tuple


class LogisticRegression:
    """Simple logistic regression implementation using Python standard library."""
    
    def __init__(self, learning_rate: float = 0.01, epochs: int = 1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = []
        self.bias = 0.0
        self.is_trained = False
    
    def sigmoid(self, z: float) -> float:
        """Sigmoid activation function."""
        return 1.0 / (1.0 + math.exp(-max(-500, min(500, z))))  # Prevent overflow
    
    def predict_proba(self, features: List[float]) -> float:
        """Predict probability using trained weights."""
        if not self.is_trained:
            return 0.5  # Default probability if not trained
        
        z = self.bias
        for i, feature in enumerate(features):
            if i < len(self.weights):
                z += feature * self.weights[i]
        
        return self.sigmoid(z)
    
    def predict(self, features: List[float]) -> int:
        """Binary prediction (0 or 1)."""
        prob = self.predict_proba(features)
        return 1 if prob >= 0.5 else 0
    
    def fit(self, X: List[List[float]], y: List[int]) -> Dict[str, Any]:
        """Train the logistic regression model."""
        if len(X) == 0 or len(X[0]) == 0:
            return {"success": False, "error": "No training data"}
        
        n_samples = len(X)
        n_features = len(X[0])
        
        # Initialize weights and bias
        self.weights = [0.0] * n_features
        self.bias = 0.0
        
        # Gradient descent
        for epoch in range(self.epochs):
            for i in range(n_samples):
                # Forward pass
                z = self.bias
                for j in range(n_features):
                    z += X[i][j] * self.weights[j]
                
                prediction = self.sigmoid(z)
                
                # Calculate gradients
                error = prediction - y[i]
                
                # Update weights
                for j in range(n_features):
                    self.weights[j] -= self.learning_rate * error * X[i][j]
                
                # Update bias
                self.bias -= self.learning_rate * error
        
        self.is_trained = True
        
        # Calculate training accuracy
        correct_predictions = 0
        for i in range(n_samples):
            pred = self.predict(X[i])
            if pred == y[i]:
                correct_predictions += 1
        
        accuracy = correct_predictions / n_samples
        
        return {
            "success": True,
            "epochs": epoch + 1,
            "training_accuracy": accuracy,
            "n_samples": n_samples,
            "n_features": n_features
        }


def prepare_training_data(task_logs: List[Dict[str, Any]]) -> Tuple[List[List[float]], List[int]]:
    """Prepare training data for the predictive model."""
    X = []
    y = []
    
    domain_mapping = {
        'marketing': 0.2,
        'sales': 0.3,
        'finance': 0.4,
        'customer_support': 0.25
    }
    
    for log in task_logs:
        # Extract features for ML model
        features = [
            log['complexity'] / 5.0,  # Normalized complexity (0-1)
            domain_mapping.get(log['domain'], 0.3),  # Domain risk
            log['latency_ms'] / 1000.0,  # Normalized latency
            log['retries'] / 5.0,  # Normalized retries
        ]
        
        X.append(features)
        y.append(1 if log['success'] else 0)
    
    return X, y


def extract_features_for_prediction(task_log: Dict[str, Any]) -> List[float]:
    """Extract features for a single task prediction."""
    domain_mapping = {
        'marketing': 0.2,
        'sales': 0.3,
        'finance': 0.4,
        'customer_support': 0.25
    }
    
    return [
        task_log['complexity'] / 5.0,  # Normalized complexity (0-1)
        domain_mapping.get(task_log['domain'], 0.3),  # Domain risk
        task_log['latency_ms'] / 1000.0,  # Normalized latency
        task_log['retries'] / 5.0,  # Normalized retries
    ]


def train_predictive_model(task_logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Train the predictive model on historical task data."""
    if len(task_logs) < 2:
        return {
            "success": False,
            "error": "Insufficient training data",
            "model": None
        }
    
    # Prepare training data
    X, y = prepare_training_data(task_logs)
    
    # Create and train model
    model = LogisticRegression(learning_rate=0.1, epochs=500)
    training_result = model.fit(X, y)
    
    return {
        "success": training_result["success"],
        "model": model,
        "training_result": training_result
    }


def predict_task_success(model: LogisticRegression, task_log: Dict[str, Any]) -> Dict[str, Any]:
    """Predict success probability for a single task."""
    if not model.is_trained:
        return {
            "predicted_success_probability": 0.5,
            "prediction": 0,
            "prediction_confidence": "low"
        }
    
    features = extract_features_for_prediction(task_log)
    success_prob = model.predict_proba(features)
    prediction = model.predict(features)
    
    # Week 2 confidence labels: "high" (>0.80), "medium" (0.60-0.80), "low" (<0.60)
    if success_prob > 0.80:
        confidence = "high"
    elif success_prob >= 0.60:
        confidence = "medium"
    else:
        confidence = "low"
    
    return {
        "predicted_success_probability": round(success_prob, 3),
        "prediction": prediction,
        "prediction_confidence": confidence
    }


def predict_all_tasks(model: LogisticRegression, task_logs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Predict success probability for all tasks."""
    results = {}
    
    for log in task_logs:
        task_id = log['task_id']
        prediction = predict_task_success(model, log)
        results[task_id] = {
            "task_log": log,
            "prediction": prediction
        }
    
    return results