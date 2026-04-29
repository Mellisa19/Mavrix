import json
import statistics
from typing import Dict, List, Any


def load_task_logs(file_path: str) -> List[Dict[str, Any]]:
    """Load task logs from JSON file."""
    with open(file_path, 'r') as f:
        return json.load(f)


def compute_historical_stats(task_logs: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Compute historical statistics per task_type."""
    stats = {}
    
    # Group by task_type
    task_type_groups = {}
    for log in task_logs:
        task_type = log['task_type']
        if task_type not in task_type_groups:
            task_type_groups[task_type] = []
        task_type_groups[task_type].append(log)
    
    # Compute stats for each task_type
    for task_type, logs in task_type_groups.items():
        success_count = sum(1 for log in logs if log['success'])
        intervention_count = sum(1 for log in logs if log['user_intervention'])
        error_count = sum(1 for log in logs if log['error_occurred'])
        
        latencies = [log['latency_ms'] for log in logs]
        complexities = [log['complexity'] for log in logs]
        retries = [log['retries'] for log in logs]
        
        stats[task_type] = {
            'total_tasks': len(logs),
            'success_rate': success_count / len(logs),
            'intervention_rate': intervention_count / len(logs),
            'error_rate': error_count / len(logs),
            'avg_latency': statistics.mean(latencies),
            'avg_complexity': statistics.mean(complexities),
            'avg_retries': statistics.mean(retries),
            'latency_std': statistics.stdev(latencies) if len(latencies) > 1 else 0,
            'retries_std': statistics.stdev(retries) if len(retries) > 1 else 0
        }
    
    return stats


def extract_features(task_log: Dict[str, Any], historical_stats: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Extract feature vector for a single task."""
    task_type = task_log['task_type']
    
    # Get historical stats for this task_type, default to 0 if not found
    hist_stats = historical_stats.get(task_type, {
        'success_rate': 0.5,
        'intervention_rate': 0.5,
        'error_rate': 0.5,
        'avg_latency': 300,
        'latency_std': 100,
        'avg_retries': 1,
        'retries_std': 1
    })
    
    # Complexity score (normalized 0-1)
    complexity_score = task_log['complexity'] / 5.0
    
    # Domain risk prior (based on domain historical performance)
    domain_risk_prior = {
        'marketing': 0.2,
        'sales': 0.3,
        'finance': 0.4,
        'customer_support': 0.25
    }.get(task_log['domain'], 0.3)
    
    # Latency ratio (current vs historical average)
    latency_ratio = task_log['latency_ms'] / max(hist_stats['avg_latency'], 1)
    
    # Historical performance metrics
    historical_success_rate = hist_stats['success_rate']
    intervention_rate = hist_stats['intervention_rate']
    error_rate = hist_stats['error_rate']
    
    # Composite risk signal (weighted combination)
    composite_risk = (
        0.3 * complexity_score +
        0.25 * domain_risk_prior +
        0.2 * min(latency_ratio / 2, 1) +  # Cap at 1
        0.15 * error_rate +
        0.1 * intervention_rate
    )
    
    return {
        'complexity_score': complexity_score,
        'domain_risk_prior': domain_risk_prior,
        'latency_ratio': latency_ratio,
        'historical_success_rate': historical_success_rate,
        'intervention_rate': intervention_rate,
        'error_rate': error_rate,
        'composite_risk_signal': composite_risk
    }


def extract_ml_features(task_log: Dict[str, Any]) -> List[float]:
    """Extract ML feature vector for predictive model."""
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


def prepare_ml_training_data(task_logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Prepare training data for ML model."""
    X = []
    y = []
    
    for log in task_logs:
        features = extract_ml_features(log)
        X.append(features)
        y.append(1 if log['success'] else 0)
    
    return {
        'X': X,
        'y': y,
        'n_samples': len(X),
        'n_features': len(X[0]) if X else 0
    }


def process_all_tasks(file_path: str) -> Dict[str, Any]:
    """Process all tasks and return features with historical stats."""
    task_logs = load_task_logs(file_path)
    historical_stats = compute_historical_stats(task_logs)
    
    results = {}
    for log in task_logs:
        task_id = log['task_id']
        features = extract_features(log, historical_stats)
        ml_features = extract_ml_features(log)
        results[task_id] = {
            'task_log': log,
            'features': features,
            'ml_features': ml_features
        }
    
    # Prepare ML training data
    ml_training_data = prepare_ml_training_data(task_logs)
    
    return {
        'historical_stats': historical_stats,
        'task_features': results,
        'ml_training_data': ml_training_data,
        'raw_task_logs': task_logs
    }
