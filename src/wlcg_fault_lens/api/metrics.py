
"""
Prometheus metrics for the CloudGuard-WLCG API.

Tracks HTTP request volume and latency using bounded labels.
"""

from prometheus_client import Counter, Histogram

HTTP_REQUESTS = Counter(
    "cloudguard_http_requests_total",
    "Total number of HTTP requests received by CloudGuard-WLCG.",
    ["method", "endpoint", "http_status"],
)

HTTP_REQUEST_DURATION = Histogram(
    "cloudguard_http_request_duration_seconds",
    "HTTP request processing duration in seconds.",
    ["method", "endpoint"],
    buckets=(
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.25,
        0.5,
        1.0,
        2.5,
        5.0,
        10.0,
    ),
)