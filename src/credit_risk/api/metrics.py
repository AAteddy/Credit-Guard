from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
)


# ============================================================
# HTTP Metrics
# ============================================================

HTTP_REQUESTS_TOTAL = Counter(
    "credit_guard_http_requests_total",
    "Total number of HTTP requests.",
    ["method", "endpoint", "status_code"],
)


HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "credit_guard_http_request_duration_seconds",
    "HTTP request duration in seconds.",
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


HTTP_ERRORS_TOTAL = Counter(
    "credit_guard_http_errors_total",
    "Total number of HTTP error responses.",
    ["method", "endpoint", "status_code"],
)


# ============================================================
# Prediction Metrics
# ============================================================

PREDICTION_REQUESTS_TOTAL = Counter(
    "credit_guard_prediction_requests_total",
    "Total number of prediction attempts.",
    ["model_name", "model_version", "outcome"],
)


PREDICTION_DURATION_SECONDS = Histogram(
    "credit_guard_prediction_duration_seconds",
    "Prediction execution duration in seconds.",
    ["model_name", "model_version"],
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


CUSTOMERS_PREDICTED_TOTAL = Counter(
    "credit_guard_customers_predicted_total",
    "Total number of successfully predicted customers.",
    ["model_name", "model_version"],
)


PREDICTION_BATCH_SIZE = Histogram(
    "credit_guard_prediction_batch_size",
    "Number of customers in a successful prediction request.",
    ["model_name", "model_version"],
    buckets=(
        1,
        5,
        10,
        25,
        50,
        100,
        250,
        500,
        1000,
    ),
)


# ============================================================
# Model Availability
# ============================================================

MODEL_LOADED = Gauge(
    "credit_guard_model_loaded",
    "Whether the model is loaded: 1 for loaded, 0 otherwise.",
    ["model_name", "model_version"],
)