from fastapi import APIRouter, Request

from credit_risk.api.schemas import HealthResponse


router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
)
def health_check(request: Request):
    model_loaded = (
        getattr(request.app.state, "predictor", None)
        is not None
    )

    return HealthResponse(
        status="healthy" if model_loaded else "unhealthy",
        model_loaded=model_loaded,
    )