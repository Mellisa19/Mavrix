"""
anomaly_detection.py
--------------------
Mavrix AI — Phase 5 | Week 1
ML Engineer Responsibility: Anomaly Detection
"""

import json
import statistics
from collections import defaultdict

Z_SCORE_THRESHOLD = 2.0
RETRY_HARD_CAP = 3
MIN_SAMPLES_FOR_STATS = 3


class AnomalyDetector:

    def __init__(self, task_logs):
        self.logs = task_logs
        self._baselines = self._build_baselines()

    def _build_baselines(self):
        buckets = defaultdict(lambda: {"latencies": [], "retries": []})
        for log in self.logs:
            t = log["task_type"]
            buckets[t]["latencies"].append(log["latency_ms"])
            buckets[t]["retries"].append(log["retries"])

        baselines = {}
        for task_type, b in buckets.items():
            n = len(b["latencies"])
            baselines[task_type] = {
                "latency_mean": statistics.mean(b["latencies"]),
                "latency_std": statistics.stdev(b["latencies"]) if n >= 2 else 0,
                "retry_mean": statistics.mean(b["retries"]),
                "retry_std": statistics.stdev(b["retries"]) if n >= 2 else 0,
                "sample_count": n,
            }
        return baselines

    @staticmethod
    def _z_score(value, mean, std):
        if std == 0:
            return 0.0
        return abs((value - mean) / std)

    @staticmethod
    def _assign_severity(reasons):
        if len(reasons) >= 3:
            return "high", True
        if len(reasons) == 2:
            return "medium", True
        if len(reasons) == 1:
            if any("cold_start" in r for r in reasons):
                return "low", False
            return "medium", False
        return "none", False

    def detect(self, feature_vector):
        task_type = feature_vector["task_type"]
        reasons = []

        baseline = self._baselines.get(task_type)

        if baseline is None or baseline["sample_count"] < MIN_SAMPLES_FOR_STATS:
            count = baseline["sample_count"] if baseline else 0
            reasons.append(
                f"cold_start: task type '{task_type}' has {count} historical "
                f"sample(s) (minimum {MIN_SAMPLES_FOR_STATS} required)"
            )
        else:
            latency_std = baseline["latency_std"]
            z_threshold = 2.5 if latency_std > 200 else 2.0
            lat_z = self._z_score(
                feature_vector["latency_ms"],
                baseline["latency_mean"],
                baseline["latency_std"],
            )
            if lat_z > z_threshold:
                reasons.append(
                    f"latency_spike: {feature_vector['latency_ms']}ms is "
                    f"{lat_z:.2f} std devs above mean of "
                    f"{baseline['latency_mean']:.0f}ms"
                )
                if lat_z > 3:
                    severity = "high"
                elif severity != "high":
                    severity = "medium"

            ret_z = self._z_score(
                feature_vector["retries"],
                baseline["retry_mean"],
                baseline["retry_std"],
            )
            if ret_z > Z_SCORE_THRESHOLD:
                reasons.append(
                    f"retry_spike: {feature_vector['retries']} retries is "
                    f"{ret_z:.2f} std devs above mean"
                )

        if feature_vector["retries"] >= RETRY_HARD_CAP:
            reasons.append(
                f"retry_hard_cap: {feature_vector['retries']} retries "
                f"exceeds hard cap of {RETRY_HARD_CAP}"
            )

        if feature_vector["error_flag"] == 1 and feature_vector["intervention_flag"] == 1:
            reasons.append(
                "error_and_intervention: task both errored and required "
                "human intervention — indicates systemic failure"
            )

        anomaly_detected = len(reasons) > 0
        severity, escalate = self._assign_severity(reasons)

        return {
            "task_id": feature_vector["task_id"],
            "task_type": task_type,
            "domain": feature_vector["domain"],
            "anomaly_detected": anomaly_detected,
            "anomaly_reasons": reasons,
            "severity": severity,
            "escalate_to_guardrail": escalate,
        }

    def detect_batch(self, feature_vectors):
        return [self.detect(fv) for fv in feature_vectors]

    def get_baselines(self):
        return self._baselines