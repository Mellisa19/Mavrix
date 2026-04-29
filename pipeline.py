"""
pipeline.py
-----------
Mavrix AI — Phase 5 | Week 2
Main Pipeline Runner with Predictive Modeling
"""

import json
import sys
import os

# Add the models directory to the path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

from models.feature_engineering import process_all_tasks
from models.confidence_scoring import ConfidenceScorer
from models.anomaly_detection import AnomalyDetector
from models.predictive_model import train_predictive_model, predict_all_tasks


def main():
    """Main pipeline that integrates all modules with Week 2 enhancements."""
    
    # File path to task logs
    task_logs_path = os.path.join(os.path.dirname(__file__), 'sample_data', 'task_logs.json')
    
    print("🚀 Starting Mavrix AI Phase 5 Evaluation & Feedback Loop Pipeline - Week 2")
    print("=" * 70)
    
    # Step 1: Feature Engineering
    print("\n📊 Step 1: Feature Engineering")
    feature_results = process_all_tasks(task_logs_path)
    task_features = feature_results['task_features']
    historical_stats = feature_results['historical_stats']
    raw_task_logs = feature_results['raw_task_logs']
    
    print(f"✅ Processed {len(task_features)} tasks")
    print(f"✅ Computed historical stats for {len(historical_stats)} task types")
    
    # Step 1.5: Predictive Modeling (Week 2)
    print("\n🤖 Step 1.5: Predictive Modeling")
    model_training = train_predictive_model(raw_task_logs)
    
    if model_training['success']:
        model = model_training['model']
        training_result = model_training['training_result']
        print(f"✅ Model trained successfully")
        print(f"   Training accuracy: {training_result['training_accuracy']:.2%}")
        print(f"   Training samples: {training_result['n_samples']}")
        
        # Generate predictions for all tasks
        predictions = predict_all_tasks(model, raw_task_logs)
        print(f"✅ Generated predictions for {len(predictions)} tasks")
    else:
        print(f"⚠️  Model training failed: {model_training['error']}")
        print("   Using legacy confidence scoring without predictions")
        predictions = None
    
    # Step 2: Enhanced Confidence Scoring (Week 2)
    print("\n🎯 Step 2: Enhanced Confidence Scoring")
    confidence_scorer = ConfidenceScorer()
    
    confidence_results = []
    for task_id, task_data in task_features.items():
        task_log = task_data['task_log']
        features = task_data['features']
        
        # Create feature vector for confidence scorer
        feature_vector = {
            'task_id': task_id,
            'task_type': task_log['task_type'],
            'domain': task_log['domain'],
            'complexity_score': features['complexity_score'],
            'domain_risk_prior': features['domain_risk_prior'],
            'latency_ms': task_log['latency_ms'],
            'latency_ratio': features['latency_ratio'],
            'retries': task_log['retries'],
            'error_flag': int(task_log['error_occurred']),
            'intervention_flag': int(task_log['user_intervention']),
            'hist_success_rate': features['historical_success_rate'],
            'hist_intervention_rate': features['intervention_rate'],
            'hist_error_rate': features['error_rate']
        }
        
        if predictions and task_id in predictions:
            prediction = predictions[task_id]['prediction']
            confidence_result = confidence_scorer.score_with_prediction(feature_vector, prediction)
        else:
            confidence_result = confidence_scorer.score(feature_vector)
        
        confidence_results.append(confidence_result)
    
    print(f"✅ Scored {len(confidence_results)} tasks")
    
    # Step 3: Anomaly Detection
    print("\n🚨 Step 3: Anomaly Detection")
    anomaly_detector = AnomalyDetector(raw_task_logs)
    
    # Convert task features to feature vectors for anomaly detector
    feature_vectors = []
    for task_id, task_data in task_features.items():
        task_log = task_data['task_log']
        features = task_data['features']
        
        feature_vector = {
            'task_id': task_id,
            'task_type': task_log['task_type'],
            'domain': task_log['domain'],
            'latency_ms': task_log['latency_ms'],
            'retries': task_log['retries'],
            'error_flag': int(task_log['error_occurred']),
            'intervention_flag': int(task_log['user_intervention'])
        }
        feature_vectors.append(feature_vector)
    
    anomaly_results = anomaly_detector.detect_batch(feature_vectors)
    
    print(f"✅ Analyzed {len(anomaly_results)} tasks for anomalies")
    
    # Step 4: Integration and Final Results
    print("\n🔗 Step 4: Integration & Final Results")
    print("=" * 70)
    
    final_results = []
    
    # Create mapping for easier lookup
    confidence_map = {cr['task_id']: cr for cr in confidence_results}
    anomaly_map = {ar['task_id']: ar for ar in anomaly_results}
    
    for task_id in task_features.keys():
        task_log = task_features[task_id]['task_log']
        confidence_data = confidence_map[task_id]
        anomaly_data = anomaly_map[task_id]
        
        # Determine final action - anomaly escalation overrides confidence score
        if anomaly_data['escalate_to_guardrail']:
            final_action = "escalate_to_guardrail"
        else:
            final_action = confidence_data['recommended_action']
        
        result = {
            'task_id': task_id,
            'task_type': task_log['task_type'],
            'domain': task_log['domain'],
            'confidence_score': confidence_data['confidence_score'],
            'confidence_tier': confidence_data['confidence_tier'],
            'anomaly_detected': anomaly_data['anomaly_detected'],
            'anomaly_severity': anomaly_data['severity'],
            'escalate_to_guardrail': anomaly_data['escalate_to_guardrail'],
            'anomaly_reasons': anomaly_data['anomaly_reasons'],
            'final_action': final_action
        }
        
        # Add prediction data if available (Week 2 enhancement)
        if 'predicted_success_probability' in confidence_data:
            result['predicted_success_probability'] = confidence_data['predicted_success_probability']
            result['prediction_confidence'] = confidence_data['prediction_confidence']
        
        final_results.append(result)
    
    # Print results in a formatted way
    print(f"\n📋 FINAL RESULTS FOR {len(final_results)} TASKS:")
    print("-" * 70)
    
    for i, result in enumerate(final_results, 1):
        print(f"\n{i}. Task: {result['task_id']} ({result['task_type']} | {result['domain']})")
        print(f"   Confidence Score: {result['confidence_score']}/100 ({result['confidence_tier']})")
        
        # Show prediction data if available (Week 2 enhancement)
        if 'predicted_success_probability' in result:
            print(f"   Prediction: {result['predicted_success_probability']:.1%} success probability ({result['prediction_confidence']} confidence)")
        
        print(f"   Anomaly Detected: {result['anomaly_detected']}")
        if result['anomaly_detected']:
            print(f"   Anomaly Severity: {result['anomaly_severity']}")
            print(f"   Anomaly Reasons: {', '.join(result['anomaly_reasons'])}")
        print(f"   Final Action: {result['final_action'].upper()}")
    
    # Summary statistics
    print(f"\n📈 SUMMARY STATISTICS:")
    print("-" * 30)
    total_tasks = len(final_results)
    anomalies_detected = sum(1 for r in final_results if r['anomaly_detected'])
    escalated = sum(1 for r in final_results if r['escalate_to_guardrail'])
    high_confidence = sum(1 for r in final_results if r['confidence_tier'] == 'HIGH')
    medium_confidence = sum(1 for r in final_results if r['confidence_tier'] == 'MEDIUM')
    low_confidence = sum(1 for r in final_results if r['confidence_tier'] == 'LOW')
    
    print(f"Total Tasks: {total_tasks}")
    print(f"Anomalies Detected: {anomalies_detected} ({anomalies_detected/total_tasks*100:.1f}%)")
    print(f"Escalated to Guardrail: {escalated} ({escalated/total_tasks*100:.1f}%)")
    print(f"High Confidence: {high_confidence} ({high_confidence/total_tasks*100:.1f}%)")
    print(f"Medium Confidence: {medium_confidence} ({medium_confidence/total_tasks*100:.1f}%)")
    print(f"Low Confidence: {low_confidence} ({low_confidence/total_tasks*100:.1f}%)")
    
    # Save detailed results to JSON file
    output_path = os.path.join(os.path.dirname(__file__), 'pipeline_results.json')
    with open(output_path, 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print(f"\n💾 Detailed results saved to: {output_path}")
    print("\n✨ Week 2 Pipeline execution completed successfully!")
    
    return final_results


if __name__ == "__main__":
    main()