import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from .config import (
    MODEL_NAME,
    MODEL_PATH,
    MODEL_VERSION,
    MANIFEST_PATH,
    POLICY_PATH,
)

from .preprocessing import prepare_model_features


class ModelArtifactError(RuntimeError):
    """Raised when a model artifact is missing or invalid."""
    
class ModelPredictionError(RuntimeError):
    """Raised when model inference fails."""
    
class DecisionPolicyError(RuntimeError):
    """Raised when a decision policy cannot be applied."""
    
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
        
        self.positive_class = None
        self.negative_class = None
        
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
            
        # 7. Verify decision policy identity.

        policy_model_name = self.decision_policy.get(
            "model_name"
        )

        policy_model_version = self.decision_policy.get(
            "model_version"
        )

        if policy_model_name != self.model_name:
            raise ModelArtifactError(
                f"Decision policy model name mismatch: "
                f"expected {self.model_name}, "
                f"got {policy_model_name}"
            )

        if policy_model_version != self.model_version:
            raise ModelArtifactError(
                f"Decision policy model version mismatch: "
                f"expected {self.model_version}, "
                f"got {policy_model_version}"
            )
            
        # 8. Verify the decision policy's comparison operator.
        if self.decision_policy.get("comparison_operator") != ">=":
            raise ModelArtifactError(
                "Unsupported decision comparison operator."
            )
        
        # 9. Validate decision threshold
        threshold = self.decision_policy.get("decision_threshold")

        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0 <= threshold <= 1
        ):
            raise ModelArtifactError(
                "Decision threshold must be a finite "
                "number between 0 and 1."
            )

        self.threshold = float(threshold)
            
        # 10. Validate decision policy classes.
        self.positive_class = self.decision_policy.get(
            "positive_class"
        )

        self.negative_class = self.decision_policy.get(
            "negative_class"
        )

        if type(self.positive_class) is not int:
            raise ModelArtifactError(
                "Invalid positive class in decision policy."
            )

        if type(self.negative_class) is not int:
            raise ModelArtifactError(
                "Invalid negative class in decision policy."
            )

        if self.positive_class == self.negative_class:
            raise ModelArtifactError(
                "Positive and negative classes must be different."
            )

        if {self.positive_class, self.negative_class} != {0, 1}:
            raise ModelArtifactError(
                "Decision policy must define binary classes 0 and 1."
            )

        model_classes = np.asarray(self.model.classes_)

        if (
            model_classes.ndim != 1
            or len(model_classes) != 2
            or set(model_classes.tolist()) != {
                self.positive_class,
                self.negative_class,
            }
        ):
            raise ModelArtifactError(
                "Decision policy classes do not match model classes."
            )
            
        # # 9. Verify the model's expected feature count.
        # expected_feature_count = self.manifest["features"]["feature_count"]
        
        # if self.model.n_features_in_ != expected_feature_count:
        #     raise ModelArtifactError(
        #         f"Model feature count mismatch: expected {expected_feature_count}, got {self.model.n_features_in_}"
        #     )
            
        # print(
        #     f"Model loaded successfully: "
        #     f"{self.model_name} v{self.model_version}"
        # )
        
    def predict_probability(
        self,
        df: pd.DataFrame,
    ) -> np.ndarray:
        """
        Predict the probability of default for each customer.

        Parameters
        ----------
        df : pd.DataFrame
            Raw customer input containing the required features.

        Returns
        -------
        np.ndarray
            One default probability per customer.

        Raises
        ------
        InputValidationError
            If the raw customer input is invalid.

        FeaturePreparationError
            If feature preparation fails.

        ModelPredictionError
            If model inference or output validation fails.
        """

        # --------------------------------------------------
        # 1. Prepare model-ready features
        # --------------------------------------------------

        feature_names = self.manifest["features"]["feature_names"]

        model_df = prepare_model_features(
            df,
            feature_names,
        )

        # --------------------------------------------------
        # 2. Execute probability prediction
        # --------------------------------------------------

        try:
            probabilities = self.model.predict_proba(model_df)

        except Exception as exc:
            raise ModelPredictionError(
                f"Model probability prediction failed: {exc}"
            ) from exc

        # --------------------------------------------------
        # 3. Validate prediction output
        # --------------------------------------------------

        probabilities = np.asarray(probabilities)

        if probabilities.ndim != 2:
            raise ModelPredictionError(
                "Expected a two-dimensional probability array."
            )

        if probabilities.shape[0] != len(model_df):
            raise ModelPredictionError(
                "Prediction count does not match input row count."
            )

        if not np.isfinite(probabilities).all():
            raise ModelPredictionError(
                "Model returned non-finite probabilities."
            )

        if np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ModelPredictionError(
                "Model returned probabilities outside [0, 1]."
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-6,
        ):
            raise ModelPredictionError(
                "Predicted probabilities do not sum to 1."
            )

        # --------------------------------------------------
        # 4. Identify the default class
        # --------------------------------------------------

        classes = np.asarray(self.model.classes_)

        if probabilities.shape[1] != len(classes):
            raise ModelPredictionError(
                "Probability columns do not match model classes."
            )

        default_class_indices = np.flatnonzero(
            classes == self.positive_class
            )

        if len(default_class_indices) != 1:
            raise ModelPredictionError(
                f"Positive class {self.positive_class} "
                f"was not uniquely identified."
            )

        default_class_index = default_class_indices[0]

        # --------------------------------------------------
        # 5. Extract default probabilities
        # --------------------------------------------------

        return probabilities[:, default_class_index]
    
    
    def apply_decision_policy(
        self,
        probabilities: np.ndarray,
    ) -> np.ndarray:
        """
        Convert default probabilities into binary predictions.

        Parameters
        ----------
        probabilities : np.ndarray
            One probability of default per customer.

        Returns
        -------
        np.ndarray
            Binary predictions according to the decision policy.

        Raises
        ------
        DecisionPolicyError
            If the probabilities are invalid.
        """

        # --------------------------------------------------
        # 1. Convert probabilities into a NumPy array
        # --------------------------------------------------

        try:
            probabilities = np.asarray(
                probabilities,
                dtype=float,
            )

        except (TypeError, ValueError) as exc:
            raise DecisionPolicyError(
                "Probabilities must contain numeric values."
            ) from exc

        # --------------------------------------------------
        # 2. Validate probability dimensions
        # --------------------------------------------------

        if probabilities.ndim != 1:
            raise DecisionPolicyError(
                "Expected a one-dimensional probability array."
            )

        # --------------------------------------------------
        # 3. Validate non-empty probabilities
        # --------------------------------------------------

        if probabilities.size == 0:
            raise DecisionPolicyError(
                "Probability array cannot be empty."
            )

        # --------------------------------------------------
        # 4. Validate finite values
        # --------------------------------------------------

        if not np.isfinite(probabilities).all():
            raise DecisionPolicyError(
                "Probabilities must be finite."
            )

        # --------------------------------------------------
        # 5. Validate probability range
        # --------------------------------------------------

        if np.any(probabilities < 0) or np.any(
            probabilities > 1
        ):
            raise DecisionPolicyError(
                "Probabilities must be between 0 and 1."
            )

        # --------------------------------------------------
        # 6. Apply decision threshold
        # --------------------------------------------------

        predictions = np.where(
            probabilities >= self.threshold,
            self.positive_class,
            self.negative_class,
        )

        return predictions
    
    
    def predict(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Execute the complete credit-risk prediction process.

        Parameters
        ----------
        df : pd.DataFrame
            Raw customer input containing the required features.

        Returns
        -------
        pd.DataFrame
            Prediction results containing:
            - default_probability
            - predicted_class

        Raises
        ------
        InputValidationError
            If the raw customer input is invalid.

        FeaturePreparationError
            If feature preparation fails.

        ModelPredictionError
            If model inference fails.

        DecisionPolicyError
            If the decision policy cannot be applied.
        """

        # --------------------------------------------------
        # 1. Predict default probabilities
        # --------------------------------------------------

        probabilities = self.predict_probability(df)

        # --------------------------------------------------
        # 2. Apply the decision policy
        # --------------------------------------------------

        predictions = self.apply_decision_policy(
            probabilities
        )

        # --------------------------------------------------
        # 3. Construct prediction results
        # --------------------------------------------------

        results = pd.DataFrame(
            {
                "default_probability": probabilities,
                "predicted_class": predictions,
            },
            index=df.index,
        )

        return results