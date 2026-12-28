from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from credit_risk.validation import (
    ALLOWED_CATEGORICAL_VALUES,
    ALLOWED_REPAYMENT_VALUES,
)


# ============================================================
# API Configuration
# ============================================================

MAX_BATCH_SIZE = 1000

CUSTOMER_REQUEST_EXAMPLE = {
    "limit_bal": 200000,
    "sex": 1,
    "education": 2,
    "marriage": 1,
    "age": 35,

    "pay_0": 0,
    "pay_2": 0,
    "pay_3": 0,
    "pay_4": 0,
    "pay_5": 0,
    "pay_6": 0,

    "bill_amt1": 45000,
    "bill_amt2": 42000,
    "bill_amt3": 40000,
    "bill_amt4": 38000,
    "bill_amt5": 35000,
    "bill_amt6": 32000,

    "pay_amt1": 10000,
    "pay_amt2": 9500,
    "pay_amt3": 9000,
    "pay_amt4": 8500,
    "pay_amt5": 8000,
    "pay_amt6": 7500,
}


# ============================================================
# Reusable Constrained Types
# ============================================================

PositiveAmount = Annotated[
    float,
    Field(
        gt=0,
        allow_inf_nan=False,
    ),
]

PaymentAmount = Annotated[
    float,
    Field(
        ge=0,
        allow_inf_nan=False,
    ),
]

BillingAmount = Annotated[
    float,
    Field(
        allow_inf_nan=False,
    ),
]

CustomerAge = Annotated[
    int,
    Field(gt=0),
]

Probability = Annotated[
    float,
    Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
    ),
]

PredictedClass = Literal[0, 1]


# ============================================================
# Customer Request Schema
# ============================================================

class CustomerRequest(BaseModel):
    
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        strict=True,
        json_schema_extra={
            "examples": [
                CUSTOMER_REQUEST_EXAMPLE
            ]
        },
    )

    # model_config = ConfigDict(
    #     extra="forbid",
    #     allow_inf_nan=False,
    #     strict=True,
    # )

    # --------------------------------------------------------
    # Customer Profile
    # --------------------------------------------------------

    limit_bal: PositiveAmount
    sex: int
    education: int
    marriage: int
    age: CustomerAge

    # --------------------------------------------------------
    # Repayment Status
    # --------------------------------------------------------

    pay_0: int
    pay_2: int
    pay_3: int
    pay_4: int
    pay_5: int
    pay_6: int

    # --------------------------------------------------------
    # Billing Amounts
    # --------------------------------------------------------

    bill_amt1: BillingAmount
    bill_amt2: BillingAmount
    bill_amt3: BillingAmount
    bill_amt4: BillingAmount
    bill_amt5: BillingAmount
    bill_amt6: BillingAmount

    # --------------------------------------------------------
    # Payment Amounts
    # --------------------------------------------------------

    pay_amt1: PaymentAmount
    pay_amt2: PaymentAmount
    pay_amt3: PaymentAmount
    pay_amt4: PaymentAmount
    pay_amt5: PaymentAmount
    pay_amt6: PaymentAmount

    # --------------------------------------------------------
    # Categorical Feature Validation
    # --------------------------------------------------------

    @field_validator("sex", "education", "marriage")
    @classmethod
    def validate_categorical_values(
        cls,
        value: int,
        info,
    ) -> int:

        field_name = info.field_name
        allowed_values = ALLOWED_CATEGORICAL_VALUES[field_name]

        if value not in allowed_values:
            raise ValueError(
                f"Invalid value for '{field_name}'. "
                f"Allowed values: {sorted(allowed_values)}."
            )

        return value

    # --------------------------------------------------------
    # Repayment Status Validation
    # --------------------------------------------------------

    @field_validator(
        "pay_0",
        "pay_2",
        "pay_3",
        "pay_4",
        "pay_5",
        "pay_6",
    )
    @classmethod
    def validate_repayment_status(
        cls,
        value: int,
    ) -> int:

        if value not in ALLOWED_REPAYMENT_VALUES:
            raise ValueError(
                "Invalid repayment status. "
                f"Allowed values: "
                f"{sorted(ALLOWED_REPAYMENT_VALUES)}."
            )

        return value


# ============================================================
# Batch Prediction Request
# ============================================================

class BatchPredictionRequest(BaseModel):
    
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "examples": [
                {
                    "customers": [
                        CUSTOMER_REQUEST_EXAMPLE,
                        CUSTOMER_REQUEST_EXAMPLE,
                    ]
                }
            ]
        },
    )

    # model_config = ConfigDict(
    #     extra="forbid",
    #     strict=True,
    # )

    customers: list[CustomerRequest] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
    )


# ============================================================
# Prediction Response
# ============================================================

class PredictionResponse(BaseModel):
    
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "examples": [
                {
                    "default_probability": 0.18,
                    "predicted_class": 0,
                    "model_name": "credit-risk-xgboost",
                    "model_version": "1.0.0",
                }
            ]
        },
    )

    # model_config = ConfigDict(
    #     extra="forbid",
    #     allow_inf_nan=False,
    # )

    default_probability: Probability

    predicted_class: PredictedClass

    model_name: str = Field(min_length=1)

    model_version: str = Field(min_length=1)


# ============================================================
# Batch Prediction Response
# ============================================================

class BatchPredictionResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    predictions: list[PredictionResponse]

    count: int = Field(ge=0)


# ============================================================
# Health Response
# ============================================================

class HealthResponse(BaseModel):

    status: str
    model_loaded: bool


# ============================================================
# Model Information Response
# ============================================================

class ModelInfoResponse(BaseModel):

    model_name: str = Field(min_length=1)

    model_version: str = Field(min_length=1)

    decision_threshold: Probability


# ============================================================
# Error Response Schemas
# ============================================================

class ValidationErrorDetail(BaseModel):

    location: list[str | int]
    type: str
    message: str


class APIError(BaseModel):

    code: str
    message: str
    details: list[ValidationErrorDetail] = Field(
        default_factory=list,
    )


class ErrorResponse(BaseModel):

    error: APIError










# from pydantic import BaseModel, ConfigDict, Field


# class CustomerRequest(BaseModel):
#     model_config = ConfigDict(
#         extra="forbid",
#         allow_inf_nan=False,
#         strict=True,
#     )

#     limit_bal: float = Field(gt=0)
#     sex: int
#     education: int
#     marriage: int
#     age: int = Field(gt=0)

#     pay_0: int
#     pay_2: int
#     pay_3: int
#     pay_4: int
#     pay_5: int
#     pay_6: int

#     bill_amt1: float
#     bill_amt2: float
#     bill_amt3: float
#     bill_amt4: float
#     bill_amt5: float
#     bill_amt6: float

#     pay_amt1: float = Field(ge=0)
#     pay_amt2: float = Field(ge=0)
#     pay_amt3: float = Field(ge=0)
#     pay_amt4: float = Field(ge=0)
#     pay_amt5: float = Field(ge=0)
#     pay_amt6: float = Field(ge=0)


# class BatchPredictionRequest(BaseModel):
#     model_config = ConfigDict(extra="forbid")

#     customers: list[CustomerRequest] = Field(
#         min_length=1,
#         max_length=1000,
#     )


# class PredictionResponse(BaseModel):
#     default_probability: float = Field(ge=0, le=1)
#     predicted_class: int
#     model_name: str
#     model_version: str


# class BatchPredictionResponse(BaseModel):
#     predictions: list[PredictionResponse]
#     count: int


# class HealthResponse(BaseModel):
#     status: str
#     model_loaded: bool


# class ModelInfoResponse(BaseModel):
#     model_name: str
#     model_version: str
#     decision_threshold: float
