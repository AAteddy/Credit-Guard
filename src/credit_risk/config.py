from pathlib import Path

# Project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Model identity.
MODEL_NAME = "credit-risk-xgboost"
MODEL_VERSION = "1.0.0"

# Prediction target.
TARGET_COLUMN = "default_payment_next_month"

# Decision policy.
DECISION_THRESHOLD = 0.30

# Feature engineering version.
FEATURE_VERSION = "1.0.0"

# Model artifact directory.
MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / MODEL_NAME
    / MODEL_VERSION
)

# Artifact paths.
MODEL_PATH = MODEL_DIR / "model.joblib"
MANIFEST_PATH = MODEL_DIR / "manifest.json"
POLICY_PATH = MODEL_DIR / "decision_policy.json"





