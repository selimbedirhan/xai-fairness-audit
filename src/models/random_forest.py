"""
src/models/random_forest.py
Random Forest Classifier wrapper with calibration and feature importance.
Compatible with SHAP TreeExplainer (exact, fast Shapley values).
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
import joblib


class RandomForestModel:
    """
    Calibrated Random Forest for binary classification.
    Calibration ensures that predicted probabilities are meaningful —
    important for fairness metrics like calibration-by-group.
    """

    def __init__(self, n_estimators: int = 300, max_depth: int = 8,
                 min_samples_leaf: int = 10, class_weight: str = "balanced",
                 calibrate: bool = True, random_state: int = 42):
        self.n_estimators    = n_estimators
        self.max_depth       = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.class_weight    = class_weight
        self.calibrate       = calibrate
        self.random_state    = random_state

        self.rf_     = None   # raw RandomForest
        self.model_  = None   # (possibly calibrated) final model
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        self.rf_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=-1
        )
        # Always fit the raw RF first so SHAP TreeExplainer can use it
        self.rf_.fit(X, y)

        if self.calibrate:
            # cv='prefit' means: use the already-fitted RF, wrap with isotonic calibration
            self.model_ = CalibratedClassifierCV(self.rf_, cv="prefit", method="isotonic")
            self.model_.fit(X, y)
        else:
            self.model_ = self.rf_

        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)

    def score(self, X, y):
        from sklearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))

    @property
    def feature_importances_(self):
        """
        Returns feature importances from the underlying RF.
        Works whether or not calibration was applied.
        """
        if hasattr(self.rf_, "feature_importances_"):
            return self.rf_.feature_importances_
        if hasattr(self.rf_, "estimator"):
            return self.rf_.estimator.feature_importances_
        raise AttributeError("Feature importances not available before fitting.")

    def get_raw_rf(self) -> RandomForestClassifier:
        """Returns the raw RandomForest for SHAP TreeExplainer."""
        return self.rf_

    def save(self, path: str):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "RandomForestModel":
        return joblib.load(path)
