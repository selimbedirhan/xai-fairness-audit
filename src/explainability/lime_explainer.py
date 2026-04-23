"""
src/explainability/lime_explainer.py

LIME (Local Interpretable Model-agnostic Explanations) for tabular data.
Fits a sparse linear model around each prediction to answer:
  "Which features pushed THIS prediction up or down?"

Works with any sklearn-compatible classifier that has predict_proba().
"""

import numpy as np
from lime.lime_tabular import LimeTabularExplainer


class LIMEExplainer:
    """
    Thin wrapper around LIME's LimeTabularExplainer that produces
    clean, dashboard-friendly outputs.
    """

    def __init__(self, X_train: np.ndarray, feature_names: list,
                 class_names=("No Recidivism", "Recidivism"),
                 mode: str = "classification", random_state: int = 42):
        """
        Parameters
        ----------
        X_train      : training data — LIME uses this to learn feature distributions
        feature_names: column names
        class_names  : output class labels for display
        """
        self.feature_names = feature_names
        self.class_names   = list(class_names)

        self.explainer = LimeTabularExplainer(
            training_data=X_train,
            feature_names=feature_names,
            class_names=list(class_names),
            mode=mode,
            discretize_continuous=True,
            random_state=random_state
        )

    def explain_instance(self, instance: np.ndarray, predict_fn,
                         num_features: int = 10,
                         num_samples: int = 5000) -> dict:
        """
        Explains a single instance.

        Parameters
        ----------
        instance   : 1-D array of feature values (already scaled)
        predict_fn : model.predict_proba (callable)
        num_features: max features to include in explanation

        Returns
        -------
        dict with:
          'prediction'      – predicted class index
          'probability'     – probability for positive class
          'features'        – list of (feature_description, weight) tuples
          'intercept'       – LIME model intercept
          'local_pred'      – LIME linear model prediction
          'explanation_obj' – raw LIME Explanation (for .show_in_notebook())
        """
        exp = self.explainer.explain_instance(
            data_row=instance,
            predict_fn=predict_fn,
            num_features=num_features,
            num_samples=num_samples,
            labels=(1,)         # explain class 1 (positive / recidivism)
        )

        prob = predict_fn(instance.reshape(1, -1))[0, 1]
        pred = int(prob >= 0.5)

        features = exp.as_list(label=1)  # [(description, weight), ...]
        intercept = exp.intercept[1]
        local_pred = exp.local_pred[0]

        return {
            "prediction": pred,
            "probability": float(prob),
            "features": features,
            "intercept": float(intercept),
            "local_pred": float(local_pred),
            "explanation_obj": exp
        }

    def top_features_df(self, instance: np.ndarray, predict_fn,
                        num_features: int = 10):
        """Returns a pandas-friendly list of dicts for Streamlit display."""
        import pandas as pd
        result = self.explain_instance(instance, predict_fn, num_features)
        rows = []
        for desc, weight in result["features"]:
            rows.append({
                "Feature Rule": desc,
                "LIME Weight": round(weight, 4),
                "Direction": "⬆ Increases risk" if weight > 0 else "⬇ Decreases risk"
            })
        return pd.DataFrame(rows), result["probability"]
