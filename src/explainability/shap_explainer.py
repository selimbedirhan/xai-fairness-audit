"""
src/explainability/shap_explainer.py

SHAP-based explainability for both Neural Network and Random Forest.
  - RF  → TreeExplainer (exact Shapley, O(T·L·D) — fast)
  - MLP → DeepExplainer / KernelExplainer (approximate)

Provides:
  - Global: summary plot data, mean |SHAP| per feature
  - Local : waterfall data for a single instance
"""

import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")   # headless — Streamlit will render from figures
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────
#  SHAP for Random Forest
# ─────────────────────────────────────────────

class SHAPTreeExplainer:
    """Exact Shapley values via TreeExplainer for tree ensembles."""

    def __init__(self, rf_model, feature_names: list):
        raw_rf = rf_model.get_raw_rf()
        self.explainer     = shap.TreeExplainer(raw_rf)
        self.feature_names = feature_names
        self.shap_values_  = None   # cached after compute()

    def compute(self, X: np.ndarray) -> np.ndarray:
        """
        Compute SHAP values for the positive class.
        Returns array of shape (n_samples, n_features).
        """
        sv = self.explainer.shap_values(X)
        # shap_values returns [neg_class, pos_class] for binary RF
        if isinstance(sv, list):
            sv = sv[1]
        self.shap_values_ = sv
        self.expected_value_ = (
            self.explainer.expected_value[1]
            if isinstance(self.explainer.expected_value, (list, np.ndarray))
            else self.explainer.expected_value
        )
        return sv

    def summary_plot(self, X: np.ndarray, max_display: int = 15) -> plt.Figure:
        """Returns a matplotlib Figure of the SHAP beeswarm summary plot."""
        sv = self.shap_values_ if self.shap_values_ is not None else self.compute(X)
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(
            sv, X,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
            plot_size=None
        )
        plt.tight_layout()
        return plt.gcf()

    def bar_plot(self, X: np.ndarray, max_display: int = 15) -> plt.Figure:
        """Mean |SHAP| bar chart — global feature importance."""
        sv = self.shap_values_ if self.shap_values_ is not None else self.compute(X)
        mean_abs = np.abs(sv).mean(axis=0)
        idx = np.argsort(mean_abs)[-max_display:]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(
            [self.feature_names[i] for i in idx],
            mean_abs[idx],
            color="#E8534A"
        )
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("Global Feature Importance (SHAP)")
        plt.tight_layout()
        return fig

    def waterfall_data(self, instance_idx: int, X: np.ndarray) -> dict:
        """Returns data needed to render a waterfall chart for one instance."""
        sv = self.shap_values_ if self.shap_values_ is not None else self.compute(X)
        values    = sv[instance_idx]
        base_val  = self.expected_value_
        feature_vals = X[instance_idx]
        return {
            "base_value": base_val,
            "shap_values": values,
            "feature_names": self.feature_names,
            "feature_values": feature_vals
        }


# ─────────────────────────────────────────────
#  SHAP for Neural Network
# ─────────────────────────────────────────────

class SHAPDeepExplainer:
    """
    Approximate Shapley values for the Keras MLP via DeepExplainer.
    Uses a background sample (100 points) to estimate E[f(x)].
    Falls back to KernelExplainer if DeepExplainer fails.
    """

    def __init__(self, nn_model, X_background: np.ndarray, feature_names: list):
        self.feature_names = feature_names
        self.shap_values_  = None

        background = shap.sample(X_background, 100, random_state=42)
        keras_model = nn_model.get_keras_model()

        try:
            self.explainer = shap.DeepExplainer(keras_model, background)
            self._mode = "deep"
        except Exception:
            # Fallback: KernelExplainer (slower but universal)
            predict_fn = lambda x: nn_model.predict_proba(x)[:, 1]
            self.explainer = shap.KernelExplainer(predict_fn, background)
            self._mode = "kernel"

    def compute(self, X: np.ndarray, sample_size: int = 200) -> np.ndarray:
        X_sample = X[:sample_size]
        if self._mode == "deep":
            sv = self.explainer.shap_values(X_sample)
            if isinstance(sv, list):
                sv = sv[0]          # DeepExplainer returns list for single output
        else:
            sv = self.explainer.shap_values(X_sample, nsamples=100)
        self.shap_values_ = sv
        self.X_used_       = X_sample
        self.expected_value_ = (
            self.explainer.expected_value[0]
            if isinstance(self.explainer.expected_value, (list, np.ndarray))
            else self.explainer.expected_value
        )
        return sv

    def bar_plot(self, X: np.ndarray, max_display: int = 15) -> plt.Figure:
        sv = self.shap_values_ if self.shap_values_ is not None else self.compute(X)
        mean_abs = np.abs(sv).mean(axis=0)
        idx = np.argsort(mean_abs)[-max_display:]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(
            [self.feature_names[i] for i in idx],
            mean_abs[idx],
            color="#5B8DB8"
        )
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("Global Feature Importance — Neural Network (SHAP)")
        plt.tight_layout()
        return fig

    def waterfall_data(self, instance_idx: int, X: np.ndarray) -> dict:
        sv = self.shap_values_ if self.shap_values_ is not None else self.compute(X)
        return {
            "base_value": self.expected_value_,
            "shap_values": sv[instance_idx],
            "feature_names": self.feature_names,
            "feature_values": X[instance_idx]
        }
