from typing import Annotated

from fastapi import APIRouter, Depends

from credit_risk.model import CreditRiskPredictor

from credit_risk.api.dependencies import get_predictor
from credit_risk.api.schemas import ModelInfoResponse


router = APIRouter(tags=["Model"])


@router.get(
    "/model/info",
    response_model=ModelInfoResponse,
)
def get_model_info(
    predictor: Annotated[
        CreditRiskPredictor,
        Depends(get_predictor),
    ],
):
    return ModelInfoResponse(
        model_name=predictor.model_name,
        model_version=predictor.model_version,
        decision_threshold=predictor.threshold,
    )