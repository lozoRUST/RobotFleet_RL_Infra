from __future__ import annotations
from prometheus_client import Counter, Gauge, Histogram, start_http_server

# Training metrics
train_step_loss = Gauge(
    "robotfleet_train_step_loss",
    "Current training step loss (total)",
)

checkpoint_export_latency_seconds = Histogram(
    "robotfleet_checkpoint_export_latency_seconds",
    "Time taken to export a checkpoint artifact",
    buckets=[0.1, 0.5, 1.0, 5.0, 10.0, 30.0],
)

sampler_online_ratio = Gauge(
    "robotfleet_sampler_online_ratio",
    "Current online/offline sampling ratio per task",
    labelnames=["task_id"],
)


def start_metrics_server(port: int = 8000) -> None:
    """Start Prometheus HTTP /metrics endpoint."""
    start_http_server(port)
