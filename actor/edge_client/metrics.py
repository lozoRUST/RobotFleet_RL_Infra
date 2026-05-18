from __future__ import annotations
from prometheus_client import Counter, Gauge, Histogram, start_http_server

# Episode upload metrics
episode_upload_latency_seconds = Histogram(
    "robotfleet_episode_upload_latency_seconds",
    "Time taken to upload an episode to the object store",
    buckets=[0.1, 0.5, 1.0, 5.0, 10.0, 60.0],
)

# Action chunk metrics
action_chunk_underrun_total = Counter(
    "robotfleet_action_chunk_underrun_total",
    "Number of times the action chunk buffer was exhausted before requery",
)

# Policy query metrics
policy_query_frequency = Gauge(
    "robotfleet_policy_query_frequency",
    "Current policy query frequency (queries per second)",
)


def start_metrics_server(port: int = 8001) -> None:
    """Start Prometheus HTTP /metrics endpoint for actor process."""
    start_http_server(port)
