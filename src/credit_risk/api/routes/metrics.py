from fastapi import APIRouter, Response

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    generate_latest,
)


router = APIRouter(
    tags=["Observability"],
)


@router.get(
    "/metrics",
    include_in_schema=False,
)
def get_metrics() -> Response:
    """
    Expose application metrics in Prometheus format.
    """

    return Response(
        content=generate_latest(),
        headers={
            "Content-Type": CONTENT_TYPE_LATEST,
        },
    )