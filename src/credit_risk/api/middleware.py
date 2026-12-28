import logging

from time import perf_counter
from uuid import uuid4

from fastapi import Request

from credit_risk.api.metrics import (
    HTTP_REQUESTS_TOTAL,
    HTTP_REQUEST_DURATION_SECONDS,
    HTTP_ERRORS_TOTAL,
)

logger = logging.getLogger(__name__)


def get_endpoint_label(request: Request) -> str:
    """
    Return the registered route template.
    
    Avoid using arbitrary URL paths as metric labels.
    """

    route = request.scope.get("route")

    return getattr(route, "path", "unmatched")


async def request_logging_middleware(
    request: Request,
    call_next,
):
    """
    Log HTTP request metadata and processing duration.
    """

    request_id = str(uuid4())

    request.state.request_id = request_id

    start_time = perf_counter()

    status_code = 500

    try:
        response = await call_next(request)

        status_code = response.status_code

        response.headers["X-Request-ID"] = request_id

        return response

    finally:
        duration_seconds = (
            perf_counter() - start_time
        )
        
        duration_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )
        
        endpoint = get_endpoint_label(request)
        
        # Exclude the metrics endpoint from HTTP metrics.
        if endpoint != "/metrics":

            HTTP_REQUESTS_TOTAL.labels(
                method=request.method,
                endpoint=endpoint,
                status_code=str(status_code),
            ).inc()

            HTTP_REQUEST_DURATION_SECONDS.labels(
                method=request.method,
                endpoint=endpoint,
            ).observe(duration_seconds)

            if status_code >= 400:
                HTTP_ERRORS_TOTAL.labels(
                    method=request.method,
                    endpoint=endpoint,
                    status_code=str(status_code),
                ).inc()


        logger.info(
            "http_request_completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "duration_ms": duration_ms,
            },
        )