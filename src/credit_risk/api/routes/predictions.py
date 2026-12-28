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

from credit_risk.api.metrics import (
    PREDICTION_REQUESTS_TOTAL,
    PREDICTION_DURATION_SECONDS,
    CUSTOMERS_PREDICTED_TOTAL,
    PREDICTION_BATCH_SIZE,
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
    
    model_labels = {
        "model_name": predictor.model_name,
        "model_version": predictor.model_version
    }
    
    try:
        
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
    
    except Exception:
        PREDICTION_REQUESTS_TOTAL.labels(
            **model_labels,
            outcome="failure",
        ).inc()
        
        # Preserve centralized exception handling.
        raise
    
    else:
        PREDICTION_REQUESTS_TOTAL.labels(
            **model_labels,
            outcome="success",
        ).inc()

        CUSTOMERS_PREDICTED_TOTAL.labels(
            **model_labels,
        ).inc(len(predictions))

        PREDICTION_BATCH_SIZE.labels(
            **model_labels,
        ).observe(len(customers))
        
        return predictions
    
    finally:
        duration_seconds = (perf_counter() - start_time)
        
        PREDICTION_DURATION_SECONDS.labels(
            **model_labels,
        ).observe(duration_seconds)

        logger.info(
            "prediction_execution_finished",
            extra={
                "batch_size": len(customers),
                "model_name": predictor.model_name,
                "model_version": predictor.model_version,
                "duration_ms": round(
                    duration_seconds * 1000,
                    2,
                ),
            },
        )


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