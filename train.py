"""
train.py
========
Trains Neural Network and Random Forest on COMPAS dataset,
evaluates both models, computes SHAP values, and saves all
artifacts to /artifacts for use by the Streamlit dashboard.

Usage:
    python train.py [--dataset compas|adult]
"""

import os
import argparse
import numpy as np
import joblib
import json
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    classification_report, confusion_matrix
)

# ── Project imports ────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_compas, load_adult, save_scaler
from src.models.neural_network import NeuralNetworkClassifier
from src.models.random_forest import RandomForestModel
from src.explainability.shap_explainer import SHAPTreeExplainer, SHAPDeepExplainer
from src.explainability.lime_explainer import LIMEExplainer
from src.fairness.metrics import audit

ARTIFACT_DIR = "artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)


def evaluate_model(model, X_test, y_test, name: str) -> dict:
    y_pred  = model.predict(X_test)
    y_prob  = model.predict_proba(X_test)[:, 1]
    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_prob)
    f1      = f1_score(y_test, y_pred)
    cm      = confusion_matrix(y_test, y_pred).tolist()
    report  = classification_report(y_test, y_pred, output_dict=True)

    print(f"\n{'='*50}")
    print(f" {name} — Evaluation Results")
    print(f"{'='*50}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  AUC-ROC  : {auc:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print(classification_report(y_test, y_pred))

    return {"accuracy": acc, "auc": auc, "f1": f1,
            "confusion_matrix": cm, "classification_report": report}


def main(dataset_name: str = "compas"):
    print(f"\n🚀 Training pipeline started — Dataset: {dataset_name.upper()}")

    # ── 1. Load data ────────────────────────────────────────────────────────
    if dataset_name == "compas":
        data = load_compas()
    else:
        data = load_adult()

    X_train = data["X_train"]
    X_test  = data["X_test"]
    y_train = data["y_train"]
    y_test  = data["y_test"]
    A_test  = data["A_test"]
    # Secondary protected attribute (gender) — COMPAS-only
    A_test_gender   = data.get("A_test_gender", None)
    gender_labels   = data.get("gender_labels", None)
    feature_names     = data["feature_names"]
    protected_labels  = data["protected_labels"]

    # ── 2. Train Random Forest ──────────────────────────────────────────────
    print("\n[1/4] Training Random Forest...")
    rf = RandomForestModel(n_estimators=300, max_depth=8, calibrate=True)
    rf.fit(X_train, y_train)
    rf_metrics = evaluate_model(rf, X_test, y_test, "Random Forest")
    rf.save(os.path.join(ARTIFACT_DIR, "rf_model.pkl"))
    print("  ✅ RF saved.")

    # ── 3. Train Neural Network ─────────────────────────────────────────────
    print("\n[2/4] Training Neural Network...")
    nn = NeuralNetworkClassifier(
        input_dim=X_train.shape[1],
        hidden_units=(128, 64, 32),
        dropout_rate=0.3,
        epochs=100,
        batch_size=256,
        patience=10
    )
    nn.fit(X_train, y_train, validation_data=(X_test, y_test))
    nn_metrics = evaluate_model(nn, X_test, y_test, "Neural Network")
    nn.save(os.path.join(ARTIFACT_DIR, "nn_model"))

    # Save training history for learning curve visualization
    history_dict = {
        k: [float(v) for v in vals]
        for k, vals in nn.history_.history.items()
    }
    with open(os.path.join(ARTIFACT_DIR, "nn_history.json"), "w") as f:
        json.dump(history_dict, f, indent=2)
    print("  ✅ NN + training history saved.")

    # ── 4. Fairness Audit ───────────────────────────────────────────────────
    print("\n[3/4] Running Fairness Audit...")

    for model, name, key in [(rf, "Random Forest", "rf"), (nn, "Neural Network", "nn")]:
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        report = audit(y_test, y_pred, A_test, protected_labels, privileged_group=0)

        print(f"\n  {name} — Fairness Summary")
        for v in report.violations:
            print(f"    {v}")

        joblib.dump(report, os.path.join(ARTIFACT_DIR, f"{key}_fairness_report.pkl"))
        np.save(os.path.join(ARTIFACT_DIR, f"{key}_y_prob.npy"), y_prob)
        np.save(os.path.join(ARTIFACT_DIR, f"{key}_y_pred.npy"), y_pred)

    print("  ✅ Race fairness reports saved.")

    # ── Gender fairness audit (COMPAS only) ─────────────────────────────────
    if A_test_gender is not None and gender_labels is not None:
        print("\n[3b/5] Running Gender Fairness Audit...")
        for model, name, key in [(rf, "Random Forest", "rf"), (nn, "Neural Network", "nn")]:
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            g_report = audit(y_test, y_pred, A_test_gender,
                             gender_labels, privileged_group=1)
            print(f"  {name} — Gender Fairness Summary")
            for v in g_report.violations:
                print(f"    {v}")
            joblib.dump(g_report,
                        os.path.join(ARTIFACT_DIR, f"{key}_fairness_report_gender.pkl"))
        np.save(os.path.join(ARTIFACT_DIR, "A_test_gender.npy"), A_test_gender)
        print("  ✅ Gender fairness reports saved.")

    # ── 5. SHAP Values ──────────────────────────────────────────────────────
    print("\n[4/4] Computing SHAP values (this may take a minute)...")

    # RF — TreeExplainer (fast, exact)
    shap_rf = SHAPTreeExplainer(rf, feature_names)
    shap_vals_rf = shap_rf.compute(X_test)
    np.save(os.path.join(ARTIFACT_DIR, "shap_values_rf.npy"), shap_vals_rf)
    joblib.dump(shap_rf, os.path.join(ARTIFACT_DIR, "shap_rf_explainer.pkl"))

    # NN — DeepExplainer (approximate, sample 200)
    shap_nn = SHAPDeepExplainer(nn, X_train, feature_names)
    shap_vals_nn = shap_nn.compute(X_test, sample_size=200)
    np.save(os.path.join(ARTIFACT_DIR, "shap_values_nn.npy"), shap_vals_nn)
    # Clear unpicklable Keras model reference before saving
    shap_nn.explainer = None
    joblib.dump(shap_nn, os.path.join(ARTIFACT_DIR, "shap_nn_explainer.pkl"))

    print("  ✅ SHAP values saved.")

    # ── 6. Save metadata ────────────────────────────────────────────────────
    metadata = {
        "dataset": dataset_name,
        "dataset_name": data["dataset_name"],
        "feature_names": feature_names,
        "protected_name": data["protected_name"],
        "protected_labels": {str(k): v for k, v in protected_labels.items()},
        "gender_labels": {str(k): v for k, v in gender_labels.items()} if gender_labels else None,
        "n_train": int(X_train.shape[0]),
        "n_test":  int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
        "rf_metrics": rf_metrics,
        "nn_metrics": nn_metrics
    }
    with open(os.path.join(ARTIFACT_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    save_scaler(data["scaler"], os.path.join(ARTIFACT_DIR, "scaler.pkl"))

    np.save(os.path.join(ARTIFACT_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(ARTIFACT_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(ARTIFACT_DIR, "y_test.npy"), y_test)
    np.save(os.path.join(ARTIFACT_DIR, "A_test.npy"), A_test)

    # ── 6b. LIME Explainer ──────────────────────────────────────────────────
    # LimeTabularExplainer cannot be pickled (contains lambda functions).
    # Instead we save a flag file and rebuild it in the dashboard from X_train.
    print("\n[5/5] Saving LIME marker (explainer rebuilt on dashboard load)...")
    open(os.path.join(ARTIFACT_DIR, "lime_ready.flag"), "w").close()
    print("  ✅ LIME marker saved.")

    print("\n" + "="*50)
    print("✅ All artifacts saved to /artifacts")
    print("   Run: streamlit run app/dashboard.py")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["compas", "adult"], default="compas")
    args = parser.parse_args()
    main(args.dataset)
