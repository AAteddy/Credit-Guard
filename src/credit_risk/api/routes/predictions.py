from typing import Annotated

import pandas as pd

from fastapi import APIRouter, Depends, HTTPException

from credit_risk.model import CreditRiskPredictor

from credit_risk.api.dependencies import get_predictor

from credit_risk.api.schemas import (
    CustomerRequest,
    BatchPredictionRequest,
    PredictionResponse,
    BatchPredictionResponse,
)


router = APIRouter(tags=["Predictions"])


PredictorDependency = Annotated[
    CreditRiskPredictor,
    Depends(get_predictor),
]


def run_prediction(
    customers: list[CustomerRequest],
    predictor: CreditRiskPredictor,
) -> list[PredictionResponse]:

    raw_data = pd.DataFrame(
        [customer.model_dump() for customer in customers]
    )

    try:
        results = predictor.predict(raw_data)

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid customer data.",
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed.",
        ) from exc

    return [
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


@router.post(
    "/predict",
    response_model=PredictionResponse,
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