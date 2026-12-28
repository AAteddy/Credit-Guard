import logging

from time import perf_counter
from typing import Annotated

import pandas as pd

from fastapi import APIRouter, Depends

from credit_risk.model import CreditRiskPredictor

from credit_risk.api.dependencies import get_predictor

from credit_risk.api.schemas import (
    CustomerRequest,
    BatchPredictionRequest,
    PredictionResponse,
    BatchPredictionResponse,
    ErrorResponse,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    tags=["Predictions"]
)


PredictorDependency = Annotated[
    CreditRiskPredictor,
    Depends(get_predictor),
]


def run_prediction(
    customers: list[CustomerRequest],
    predictor: CreditRiskPredictor,
) -> list[PredictionResponse]:
    """
    Execute model predictions for one or more customers.
    """

    start_time = perf_counter()

    raw_data = pd.DataFrame(
        [
            customer.model_dump()
            for customer in customers
        ]
    )

    results = predictor.predict(raw_data)

    predictions = [
        PredictionResponse(
            default_probability=float(
                row["default_probability"]
            ),
            predicted_class=int(
                row["predicted_class"]
            ),
            model_name=predictor.model_name,
            model_version=predictor.model_version,
        )
        for _, row in results.iterrows()
    ]

    duration_ms = round(
        (perf_counter() - start_time) * 1000,
        2,
    )

    logger.info(
        "prediction_completed",
        extra={
            "batch_size": len(customers),
            "model_name": predictor.model_name,
            "model_version": predictor.model_version,
            "duration_ms": duration_ms,
        },
    )

    return predictions


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Request validation failed.",
        },
        500: {
            "model": ErrorResponse,
            "description": "Internal prediction error.",
        },
    },
)
def predict_single(
    request: CustomerRequest,
    predictor: PredictorDependency,
):
    predictions = run_prediction(
        customers=[request],
        predictor=predictor,
    )

    return predictions[0]


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Batch request validation failed.",
        },
        500: {
            "model": ErrorResponse,
            "description": "Internal prediction error.",
        },
    },
)
def predict_batch(
    request: BatchPredictionRequest,
    predictor: PredictorDependency,
):
    predictions = run_prediction(
        customers=request.customers,
        predictor=predictor,
    )

    return BatchPredictionResponse(
        predictions=predictions,
        count=len(predictions),
    )