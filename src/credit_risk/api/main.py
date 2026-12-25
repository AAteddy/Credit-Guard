from contextlib import asynccontextmanager

from fastapi import FastAPI

from credit_risk.model import CreditRiskPredictor

from credit_risk.api.routes import (
    health,
    model_info,
    predictions,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    app.state.predictor = CreditRiskPredictor()

    yield

    # Shutdown
    del app.state.predictor


app = FastAPI(
    title="Credit Guard API",
    description=(
        "Credit risk prediction service powered by "
        "an XGBoost machine learning model."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


app.include_router(health.router)
app.include_router(model_info.router)
app.include_router(predictions.router)