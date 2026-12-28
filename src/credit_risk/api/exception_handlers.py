import logging

from fastapi import Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from credit_risk.api.schemas import (
    APIError,
    ErrorResponse,
    ValidationErrorDetail,
)

from credit_risk.validation import InputValidationError


logger = logging.getLogger(__name__)


def get_request_id(request: Request) -> str:
    """
    Retrieve the request correlation ID.
    """

    return getattr(
        request.state,
        "request_id",
        "unknown",
    )


def create_error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    details: list[ValidationErrorDetail] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """
    Create a consistent API error response.
    """

    response = ErrorResponse(
        error=APIError(
            code=code,
            message=message,
            details=details or [],
        )
    )

    response_headers = dict(headers or {})

    response_headers["X-Request-ID"] = get_request_id(
        request
    )

    return JSONResponse(
        status_code=status_code,
        content=response.model_dump(mode="json"),
        headers=response_headers,
    )


async def request_validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """
    Handle invalid request payloads.
    """

    details = [
        ValidationErrorDetail(
            location=list(error["loc"]),
            type=error["type"],
            message=error["msg"],
        )
        for error in exc.errors()
    ]

    logger.warning(
        "request_validation_failed",
        extra={
            "request_id": get_request_id(request),
            "method": request.method,
            "path": request.url.path,
            "status_code": 422,
        },
    )

    return create_error_response(
        request=request,
        status_code=422,
        code="VALIDATION_ERROR",
        message="Request validation failed.",
        details=details,
    )


async def input_validation_exception_handler(
    request: Request,
    exc: InputValidationError,
) -> JSONResponse:
    """
    Handle domain-level input validation errors.
    """

    logger.warning(
        "domain_validation_failed",
        extra={
            "request_id": get_request_id(request),
            "method": request.method,
            "path": request.url.path,
            "status_code": 422,
        },
    )

    return create_error_response(
        request=request,
        status_code=422,
        code="VALIDATION_ERROR",
        message="Invalid customer data.",
    )


async def http_exception_handler(
    request: Request,
    exc: HTTPException,
) -> JSONResponse:
    """
    Handle explicitly raised HTTP exceptions.
    """

    if isinstance(exc.detail, dict):
        code = exc.detail.get(
            "code",
            f"HTTP_{exc.status_code}",
        )

        message = exc.detail.get(
            "message",
            "HTTP request failed.",
        )

        raw_details = exc.detail.get("details", [])

        details = [
            ValidationErrorDetail.model_validate(detail)
            for detail in raw_details
        ]

    else:
        code = f"HTTP_{exc.status_code}"
        message = str(exc.detail)
        details = []

    logger.warning(
        "http_exception",
        extra={
            "request_id": get_request_id(request),
            "method": request.method,
            "path": request.url.path,
            "status_code": exc.status_code,
        },
    )

    return create_error_response(
        request=request,
        status_code=exc.status_code,
        code=code,
        message=message,
        details=details,
        headers=exc.headers,
    )


async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """
    Handle unexpected application exceptions.
    """

    logger.error(
        "unexpected_exception",
        extra={
            "request_id": get_request_id(request),
            "method": request.method,
            "path": request.url.path,
            "status_code": 500,
            "exception_type": type(exc).__name__,
        },
    )

    return create_error_response(
        request=request,
        status_code=500,
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected internal server error occurred.",
    )