"""
src/models/neural_network.py
MLP Classifier using TensorFlow/Keras.
Designed to be compatible with SHAP DeepExplainer and LIME.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.base import BaseEstimator, ClassifierMixin


# ── Reproducibility ────────────────────────────────────────────────────────
tf.random.set_seed(42)
np.random.seed(42)


def build_mlp(input_dim: int, hidden_units=(128, 64, 32),
              dropout_rate: float = 0.3) -> keras.Model:
    """
    Builds a configurable MLP for binary classification.

    Architecture:
        Input → [Dense → BatchNorm → ReLU → Dropout] × n_layers → Dense(1, sigmoid)
    """
    inputs = keras.Input(shape=(input_dim,), name="features")
    x = inputs
    for i, units in enumerate(hidden_units):
        x = keras.layers.Dense(units, name=f"dense_{i}")(x)
        x = keras.layers.BatchNormalization(name=f"bn_{i}")(x)
        x = keras.layers.Activation("relu", name=f"relu_{i}")(x)
        x = keras.layers.Dropout(dropout_rate, name=f"dropout_{i}")(x)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="output")(x)
    model = keras.Model(inputs, outputs, name="MLP_Classifier")
    return model


class NeuralNetworkClassifier(BaseEstimator, ClassifierMixin):
    """
    Sklearn-compatible wrapper around the Keras MLP.
    Allows plug-in use with SHAP, LIME, and sklearn pipelines.
    """

    def __init__(self, input_dim: int, hidden_units=(128, 64, 32),
                 dropout_rate: float = 0.3, epochs: int = 50,
                 batch_size: int = 256, learning_rate: float = 1e-3,
                 patience: int = 8):
        self.input_dim     = input_dim
        self.hidden_units  = hidden_units
        self.dropout_rate  = dropout_rate
        self.epochs        = epochs
        self.batch_size    = batch_size
        self.learning_rate = learning_rate
        self.patience      = patience
        self.model_        = None
        self.history_      = None
        self.classes_      = np.array([0, 1])

    def fit(self, X, y, validation_data=None):
        self.model_ = build_mlp(
            input_dim=X.shape[1],
            hidden_units=self.hidden_units,
            dropout_rate=self.dropout_rate
        )
        self.model_.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="binary_crossentropy",
            metrics=["accuracy", keras.metrics.AUC(name="auc")]
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=self.patience,
                restore_best_weights=True, verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=4, verbose=1
            )
        ]

        val = validation_data if validation_data else (X, y)

        self.history_ = self.model_.fit(
            X, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=val,
            callbacks=callbacks,
            verbose=1
        )
        return self

    def predict_proba(self, X):
        probs = self.model_.predict(X, verbose=0).ravel()
        return np.column_stack([1 - probs, probs])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def score(self, X, y):
        from sklearn.metrics import accuracy_score
        return accuracy_score(y, self.predict(X))

    def get_keras_model(self) -> keras.Model:
        """Returns raw Keras model for SHAP DeepExplainer."""
        return self.model_

    def save(self, path: str):
        if self.model_:
            # Ensure .keras extension for TF 2.16+ compatibility
            if not path.endswith(".keras") and not path.endswith(".h5"):
                path = path + ".keras"
            self.model_.save(path)

    @classmethod
    def load(cls, path: str) -> "NeuralNetworkClassifier":
        # Support both .keras and legacy SavedModel directory
        if not path.endswith(".keras") and not path.endswith(".h5"):
            keras_path = path + ".keras"
            path = keras_path if os.path.exists(keras_path) else path
        instance = cls(input_dim=1)  # will be overwritten
        instance.model_ = keras.models.load_model(path)
        return instance
