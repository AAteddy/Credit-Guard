import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from credit_risk.logging_config import configure_logging

from credit_risk.api.middleware import (
    request_logging_middleware,
)

from credit_risk.api.exception_handlers import (
    request_validation_exception_handler,
    input_validation_exception_handler,
    http_exception_handler,
    unexpected_exception_handler,
)

from credit_risk.validation import InputValidationError

from credit_risk.model import CreditRiskPredictor

from credit_risk.api.metrics import MODEL_LOADED

from credit_risk.config import (
    MODEL_NAME,
    MODEL_VERSION,
)

from credit_risk.api.routes import (
    health,
    model_info,
    predictions,
    metrics
)


configure_logging()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage the application and model lifecycle.
    """

    # Startup
    model_gauge = MODEL_LOADED.labels(
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
    )

    model_gauge.set(0)
    
    logger.info(
        "application_starting",
        extra={
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
        },
    )

    try:
        app.state.predictor = CreditRiskPredictor()

    except Exception as exc:
        model_gauge.set(0)
        
        logger.error(
            "model_loading_failed",
            extra={
                "model_name": MODEL_NAME,
                "model_version": MODEL_VERSION,
                "exception_type": type(exc).__name__,
            },
        )

        raise
    
    model_gauge.set(1)

    logger.info(
        "model_loaded",
        extra={
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
        },
    )

    try:
        yield

    finally:
        # Shutdown
        model_gauge.set(0)
        
        if hasattr(app.state, "predictor"):
            del app.state.predictor

        logger.info("application_stopped")


app = FastAPI(
    title="Credit Guard API",
    description=(
        "Credit risk prediction service powered by "
        "an XGBoost machine learning model."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# Middleware
# --------------------------------------------------

app.middleware("http")(
    request_logging_middleware
)


# --------------------------------------------------
# Exception handlers
# --------------------------------------------------

app.add_exception_handler(
    RequestValidationError,
    request_validation_exception_handler,
)

app.add_exception_handler(
    InputValidationError,
    input_validation_exception_handler,
)

app.add_exception_handler(
    StarletteHTTPException,
    http_exception_handler,
)

app.add_exception_handler(
    Exception,
    unexpected_exception_handler,
)


# --------------------------------------------------
# Routers
# --------------------------------------------------

app.include_router(health.router)

app.include_router(model_info.router)

app.include_router(predictions.router)

app.include_router(metrics.router)