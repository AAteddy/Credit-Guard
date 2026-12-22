import json
import math
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from .config import (
    MODEL_NAME,
    MODEL_PATH,
    MODEL_VERSION,
    MANIFEST_PATH,
    POLICY_PATH,
)


class ModelArtifactError(RuntimeError):
    """Raised when a model artifact is missing or invalid."""
    
    
class CreditRiskPredictor:
    """
    Loads and manages the versioned credit-risk model artifacts.

    Responsibilities:
    - Load the fitted ML pipeline.
    - Load the decision policy.
    - Load model metadata.
    - Verify artifact consistency.
    """
    
    def __init__(
        self, 
        model_path: Path = MODEL_PATH,
        policy_path: Path = POLICY_PATH,
        manifest_path: Path = MANIFEST_PATH
    ):
        self.model_path = Path(model_path)
        self.policy_path = Path(policy_path)
        self.manifest_path = Path(manifest_path)

        self.model = None
        self.decision_policy = None
        self.manifest = None
        
        self.model_name = None
        self.model_version = None
        self.threshold = None
        
        # Load and validate the model artifacts during initialization.
        self._load_artifacts()
    
    def _load_artifacts(self):
        """Load and validate all model artifacts."""
        
        # 1. Verify that all required artifact files exist.
        artifact_paths = [
            self.model_path, 
            self.policy_path, 
            self.manifest_path
        ]
        
        for path in artifact_paths:
            if not path.is_file():
                raise ModelArtifactError(
                    f"Required model artifact not found: {path}"
                )
                
        try:
            # 2. Load the fitted ML pipeline.
            self.model = joblib.load(self.model_path)
            
            # 3. Load the decision policy.
            with open(self.policy_path, "r") as file:
                self.decision_policy = json.load(file)
                
            # 4. Load model metadata (manifest).
            with open(self.manifest_path, "r") as file:
                self.manifest = json.load(file)
                
        except Exception as exc:
            raise ModelArtifactError(
                f"Failed to load model artifacts: {exc}"
            ) from exc
            
        # 5. Verify that the loaded object is a scikit-learn pipeline.
        if not isinstance(self.model, Pipeline):
            raise ModelArtifactError(
                f"Loaded model is not a scikit-learn pipeline: {type(self.model)}"
            )
        
        # 6. Verify model identity and version.
        self.model_name = self.manifest["model"]["name"]
        self.model_version = self.manifest["model"]["version"]
        
        if self.model_name != MODEL_NAME:
            raise ModelArtifactError(
                f"Model name mismatch: expected {MODEL_NAME}, got {self.model_name}"
            )
            
        if self.model_version != MODEL_VERSION:
            raise ModelArtifactError(
                f"Model version mismatch: expected {MODEL_VERSION}, got {self.model_version}"
            )
            
        # 7. Retrieve the decision threshold
        self.threshold = self.decision_policy.get("decision_threshold")
        if (
            not isinstance(self.threshold, (int, float)) 
            or not math.isfinite(self.threshold) 
            or not (0 <= self.threshold <= 1)
        ): 
            raise ModelArtifactError(
                f"Invalid decision threshold: {self.threshold} in decision policy {self.policy_path}"
            )
            
        # 8. Verify the decision policy's comparison operator.
        if self.decision_policy.get("comparison_operator") != ">=":
            raise ModelArtifactError(
                "Unsupported decision comparison operator."
            )
            
        # 9. Verify the model's expected feature count.
        expected_feature_count = self.manifest["features"]["feature_count"]
        
        if self.model.n_features_in_ != expected_feature_count:
            raise ModelArtifactError(
                f"Model feature count mismatch: expected {expected_feature_count}, got {self.model.n_features_in_}"
            )
            
        print(
            f"Model loaded successfully: "
            f"{self.model_name} v{self.model_version}"
        )