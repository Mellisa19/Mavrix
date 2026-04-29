"""
confidence_scoring.py
---------------------
Mavrix AI — Phase 5 | Week 1
ML Engineer Responsibility: Confidence Scoring Engine
"""

import json
from typing import Dict, Any

WEIGHTS = {
    "hist_success_rate": 0.35,
    "complexity_penalty": 0.20,
    "domain_risk_penalty": 0.15,
    "error_penalty": 0.15,
    "intervention_penalty": 0.10,
    "latency_penalty": 0.05,
}

CONFIDENCE_THRESHOLDS = {"high": 85, "medium": 60, "low": 0}
LATENCY_PENALTY_THRESHOLD = 1.5


class ConfidenceScorer:

    def __init__(self):
        self.weights = WEIGHTS
        self.thresholds = CONFIDENCE_THRESHOLDS

    def _compute_raw_score(self, fv):
        breakdown = {}

        base = fv["hist_success_rate"] * self.weights["hist_success_rate"]
        breakdown["hist_success_contribution"] = round(base, 4)

        complexity_contrib = (1 - fv["complexity_score"]) * self.weights["complexity_penalty"]
        breakdown["complexity_contribution"] = round(complexity_contrib, 4)

        domain_contrib = (1 - fv["domain_risk_prior"]) * self.weights["domain_risk_penalty"]
        breakdown["domain_contribution"] = round(domain_contrib, 4)

        error_deduction = fv["error_flag"] * self.weights["error_penalty"]
        breakdown["error_deduction"] = round(error_deduction, 4)

        intervention_deduction = fv["intervention_flag"] * self.weights["intervention_penalty"]
        breakdown["intervention_deduction"] = round(intervention_deduction, 4)

        latency_deduction = 0.0
        if fv["latency_ratio"] > LATENCY_PENALTY_THRESHOLD:
            overage = fv["latency_ratio"] - LATENCY_PENALTY_THRESHOLD
            latency_deduction = min(overage * 0.05, self.weights["latency_penalty"])
        breakdown["latency_deduction"] = round(latency_deduction, 4)

        raw_score = (
            base + complexity_contrib + domain_contrib
            - error_deduction - intervention_deduction - latency_deduction
        )
        raw_score = max(0.0, min(1.0, raw_score))
        breakdown["raw_score"] = round(raw_score, 4)

        return raw_score, breakdown

    def _get_routing_decision(self, score):
        if score >= self.thresholds["high"]:
            return "proceed"
        elif score >= self.thresholds["medium"]:
            return "proceed_with_monitoring"
        return "escalate_to_guardrail"

    def _tier_label(self, score):
        if score >= self.thresholds["high"]:
            return "HIGH"
        elif score >= self.thresholds["medium"]:
            return "MEDIUM"
        return "LOW"

    def score(self, feature_vector):
        raw_score, breakdown = self._compute_raw_score(feature_vector)
        confidence_score = round(raw_score * 100)
        return {
            "task_id": feature_vector["task_id"],
            "task_type": feature_vector["task_type"],
            "domain": feature_vector["domain"],
            "confidence_score": confidence_score,
            "confidence_tier": self._tier_label(confidence_score),
            "recommended_action": self._get_routing_decision(confidence_score),
            "score_breakdown": breakdown,
        }

    def score_batch(self, feature_vectors):
        return [self.score(fv) for fv in feature_vectors]

    def score_with_prediction(self, feature_vector, prediction):
        """
        Enhanced scoring using Week 2 formula: final_confidence = (historical_score × 0.6) + (predicted_probability × 100 × 0.4)
        """
        # Calculate historical confidence score
        historical_result = self.score(feature_vector)
        historical_score = historical_result['confidence_score']
        
        # Get predicted success probability
        predicted_probability = prediction['predicted_success_probability']
        
        # Apply Week 2 formula
        final_confidence = (historical_score * 0.6) + (predicted_probability * 100 * 0.4)
        
        # Ensure score is within 0-100 range
        final_confidence = max(0, min(100, final_confidence))
        
        # Determine confidence tier and routing decision
        if final_confidence >= 85:
            confidence_tier = "HIGH"
            routing_decision = "proceed"
        elif final_confidence >= 60:
            confidence_tier = "MEDIUM"
            routing_decision = "proceed_with_monitoring"
        else:
            confidence_tier = "LOW"
            routing_decision = "escalate_to_guardrail"
        
        return {
            "task_id": feature_vector["task_id"],
            "task_type": feature_vector["task_type"],
            "domain": feature_vector["domain"],
            "confidence_score": round(final_confidence, 2),
            "confidence_tier": confidence_tier,
            "recommended_action": routing_decision,
            "prediction_influenced": True,
            "predicted_success_probability": predicted_probability,
            "prediction_confidence": prediction['prediction_confidence'],
            "score_breakdown": {
                'historical_score': round(historical_score, 2),
                'historical_contribution': round(historical_score * 0.6, 2),
                'predicted_probability': round(predicted_probability, 3),
                'prediction_contribution': round(predicted_probability * 100 * 0.4, 2),
                'final_confidence': round(final_confidence, 2)
            }
        }

    def calculate_enhanced_confidence_score(self, features: Dict[str, float], task_log: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate enhanced confidence score (0-100) using Week 2 formula.
        
        Week 2 Formula: final_confidence = (historical_score × 0.6) + (predicted_probability × 100 × 0.4)
        """
        
        # Calculate historical confidence score (legacy method)
        historical_score = self.score(features)['confidence_score']
        
        # Get predicted success probability
        predicted_probability = prediction['predicted_success_probability']
        
        # Apply Week 2 formula
        final_confidence = (historical_score * 0.6) + (predicted_probability * 100 * 0.4)
        
        # Ensure score is within 0-100 range
        final_confidence = max(0, min(100, final_confidence))
        
        # Determine confidence tier and routing decision
        if final_confidence >= 85:
            confidence_tier = "high"
            routing_decision = "proceed"
        elif final_confidence >= 60:
            confidence_tier = "medium"
            routing_decision = "proceed_with_monitoring"
        else:
            confidence_tier = "low"
            routing_decision = "escalate_to_guardrail"
        
        return {
            'confidence_score': round(final_confidence, 2),
            'confidence_tier': confidence_tier,
            'routing_decision': routing_decision,
            'prediction_influenced': True,
            'score_breakdown': {
                'historical_score': round(historical_score, 2),
                'historical_contribution': round(historical_score * 0.6, 2),
                'predicted_probability': round(predicted_probability, 3),
                'prediction_contribution': round(predicted_probability * 100 * 0.4, 2),
                'final_confidence': round(final_confidence, 2)
            },
            'prediction_data': prediction
        }