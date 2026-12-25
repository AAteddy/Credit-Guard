from fastapi import Request

from credit_risk.model import CreditRiskPredictor

def get_predictor(request: Request) -> CreditRiskPredictor:
    return request.app.state.predictor