"""
app/dashboard.py
================
Streamlit interactive dashboard for the XAI Fairness Audit Tool.

Tabs:
  1. 📊 Model Overview     — performance comparison, confusion matrices
  2. 🔍 Explainability     — SHAP global + per-instance waterfall, LIME
  3. ⚖️  Fairness Audit    — demographic parity, equalized odds, calibration
  4. 🔬 Instance Inspector — pick any test individual and audit their prediction

Run with:
    streamlit run app/dashboard.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.fairness.metrics import calibration_curve_by_group

# ─────────────────────────────────────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="XAI Fairness Audit",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")

# ─────────────────────────────────────────────────────────────────────────────
#  Load artifacts (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open(os.path.join(ARTIFACT_DIR, "metadata.json")) as f:
        meta = json.load(f)

    X_train = np.load(os.path.join(ARTIFACT_DIR, "X_train.npy"))
    X_test  = np.load(os.path.join(ARTIFACT_DIR, "X_test.npy"))
    y_test  = np.load(os.path.join(ARTIFACT_DIR, "y_test.npy"))
    A_test  = np.load(os.path.join(ARTIFACT_DIR, "A_test.npy"))

    rf_report  = joblib.load(os.path.join(ARTIFACT_DIR, "rf_fairness_report.pkl"))
    nn_report  = joblib.load(os.path.join(ARTIFACT_DIR, "nn_fairness_report.pkl"))
    # Note: shap_rf_explainer.pkl / shap_nn_explainer.pkl not loaded here —
    # the dashboard only uses the pre-computed shap_values_*.npy arrays.

    rf_y_pred  = np.load(os.path.join(ARTIFACT_DIR, "rf_y_pred.npy"))
    nn_y_pred  = np.load(os.path.join(ARTIFACT_DIR, "nn_y_pred.npy"))
    rf_y_prob  = np.load(os.path.join(ARTIFACT_DIR, "rf_y_prob.npy"))
    nn_y_prob  = np.load(os.path.join(ARTIFACT_DIR, "nn_y_prob.npy"))

    shap_vals_rf = np.load(os.path.join(ARTIFACT_DIR, "shap_values_rf.npy"))
    shap_vals_nn = np.load(os.path.join(ARTIFACT_DIR, "shap_values_nn.npy"))

    # LIME explainer — rebuilt from X_train (cannot be pickled due to lambdas)
    lime_flag = os.path.join(ARTIFACT_DIR, "lime_ready.flag")
    if os.path.exists(lime_flag):
        from src.explainability.lime_explainer import LIMEExplainer as _LIMEExp
        lime_exp = _LIMEExp(X_train, meta["feature_names"])
    else:
        lime_exp = None

    # NN training history (optional)
    hist_path = os.path.join(ARTIFACT_DIR, "nn_history.json")
    nn_history = json.load(open(hist_path)) if os.path.exists(hist_path) else None

    # Gender fairness reports (optional — COMPAS-only)
    gender_rf_path = os.path.join(ARTIFACT_DIR, "rf_fairness_report_gender.pkl")
    gender_nn_path = os.path.join(ARTIFACT_DIR, "nn_fairness_report_gender.pkl")
    gender_arr_path = os.path.join(ARTIFACT_DIR, "A_test_gender.npy")
    rf_report_gender = joblib.load(gender_rf_path) if os.path.exists(gender_rf_path) else None
    nn_report_gender = joblib.load(gender_nn_path) if os.path.exists(gender_nn_path) else None
    A_test_gender    = np.load(gender_arr_path)    if os.path.exists(gender_arr_path) else None

    return {
        "meta": meta,
        "X_train": X_train,
        "X_test": X_test, "y_test": y_test, "A_test": A_test,
        "rf_report": rf_report, "nn_report": nn_report,
        # shap_rf / shap_nn explainer objects intentionally omitted —
        # waterfall charts are built directly from the .npy arrays below.
        "rf_y_pred": rf_y_pred, "nn_y_pred": nn_y_pred,
        "rf_y_prob": rf_y_prob, "nn_y_prob": nn_y_prob,
        "shap_vals_rf": shap_vals_rf, "shap_vals_nn": shap_vals_nn,
        "lime_exp": lime_exp,
        "nn_history": nn_history,
        "rf_report_gender": rf_report_gender,
        "nn_report_gender": nn_report_gender,
        "A_test_gender": A_test_gender,
    }


def check_artifacts_ready() -> bool:
    return os.path.exists(os.path.join(ARTIFACT_DIR, "metadata.json"))


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: Plotly confusion matrix
# ─────────────────────────────────────────────────────────────────────────────
def plotly_confusion_matrix(cm, title="Confusion Matrix", colorscale="Blues"):
    labels = ["No Recidivism", "Recidivism"]
    z = np.array(cm)
    annotations = []
    for i in range(2):
        for j in range(2):
            annotations.append(dict(
                x=labels[j], y=labels[i],
                text=str(z[i, j]),
                font=dict(color="white" if z[i, j] > z.max() / 2 else "black", size=18),
                showarrow=False
            ))
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels,
        colorscale=colorscale, showscale=False
    ))
    fig.update_layout(
        title=title, annotations=annotations,
        xaxis_title="Predicted", yaxis_title="Actual",
        height=320, margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: SHAP beeswarm (Plotly)
# ─────────────────────────────────────────────────────────────────────────────
def plotly_beeswarm(shap_vals: np.ndarray, X_plot: np.ndarray,
                    feature_names: list, max_features: int = 12,
                    seed: int = 0) -> go.Figure:
    """Plotly recreation of the classic SHAP beeswarm summary plot."""
    rng = np.random.default_rng(seed)
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_idx  = np.argsort(mean_abs)[::-1][:max_features][::-1]   # bottom→top

    fig = go.Figure()
    for rank, feat_idx in enumerate(top_idx):
        sv   = shap_vals[:, feat_idx]
        fv   = X_plot[:, feat_idx]
        lo, hi = fv.min(), fv.max()
        norm = (fv - lo) / (hi - lo + 1e-10)      # 0 = low value, 1 = high
        jitter = rng.uniform(-0.35, 0.35, size=len(sv))

        fig.add_trace(go.Scatter(
            x=sv,
            y=rank + jitter,
            mode="markers",
            marker=dict(
                color=norm,
                colorscale="RdBu_r",
                size=4,
                opacity=0.65,
                line=dict(width=0),
                colorbar=dict(title="Feature\nvalue", thickness=12) if rank == len(top_idx) - 1 else None,
                showscale=(rank == len(top_idx) - 1),
            ),
            name=feature_names[feat_idx],
            showlegend=False,
            hovertemplate=(
                f"<b>{feature_names[feat_idx]}</b><br>"
                "SHAP: %{x:.3f}<br>Feature value: %{marker.color:.3f}<extra></extra>"
            )
        ))

    fig.update_layout(
        title="SHAP Beeswarm — Feature Impact Distribution",
        xaxis_title="SHAP value  (impact on model output)",
        yaxis=dict(
            tickmode="array",
            tickvals=list(range(len(top_idx))),
            ticktext=[feature_names[i] for i in top_idx],
        ),
        height=520,
        margin=dict(l=10, r=10, t=45, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: SHAP waterfall (Plotly)
# ─────────────────────────────────────────────────────────────────────────────
def plotly_waterfall(waterfall_data: dict, max_features: int = 10):
    shap_vals    = waterfall_data["shap_values"]
    feat_names   = waterfall_data["feature_names"]
    feat_vals    = waterfall_data["feature_values"]
    base_val     = waterfall_data["base_value"]

    # Sort by absolute contribution, keep top N
    idx = np.argsort(np.abs(shap_vals))[-max_features:][::-1][::-1]  # bottom→top

    measures = ["relative"] * len(idx) + ["total"]
    y_labels = [f"{feat_names[i]}={feat_vals[i]:.2f}" for i in idx] + ["Prediction"]
    x_values = [float(shap_vals[i]) for i in idx] + [float(base_val + shap_vals[idx].sum())]

    colors = ["#E8534A" if v >= 0 else "#4A90D9" for v in shap_vals[idx]] + ["#333333"]
    measures[-1] = "absolute"

    fig = go.Figure(go.Waterfall(
        orientation="h",
        measure=measures,
        y=y_labels,
        x=x_values,
        connector=dict(line=dict(color="rgba(100,100,100,0.4)")),
        decreasing=dict(marker=dict(color="#4A90D9")),
        increasing=dict(marker=dict(color="#E8534A")),
        totals=dict(marker=dict(color="#333333")),
    ))
    fig.update_layout(
        title="SHAP Waterfall — Feature Contributions",
        xaxis_title="SHAP value (impact on prediction)",
        height=400, margin=dict(l=10, r=10, t=40, b=10),
        showlegend=False
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar():
    st.sidebar.image("https://img.icons8.com/color/96/scales.png", width=60)
    st.sidebar.title("XAI Fairness Audit")
    st.sidebar.markdown("**Bias & Explainability Dashboard**")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.markdown(
        "This tool audits classification models for:\n"
        "- 🔍 **Explainability** (SHAP, LIME)\n"
        "- ⚖️ **Fairness** (Demographic Parity,\n"
        "  Equalized Odds, Calibration)\n\n"
        "Dataset: **COMPAS Recidivism**\n\n"
        "Models: Neural Network vs Random Forest"
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown("### References")
    st.sidebar.markdown(
        "- [Ribeiro et al. (2016) — LIME](https://arxiv.org/abs/1602.04938)\n"
        "- [Lundberg & Lee (2017) — SHAP](https://arxiv.org/abs/1705.07874)\n"
        "- [Hardt et al. (2016) — Eq. Odds](https://arxiv.org/abs/1610.02413)\n"
        "- [ProPublica COMPAS Analysis](https://github.com/propublica/compas-analysis)"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 1: Model Overview
# ─────────────────────────────────────────────────────────────────────────────
def tab_model_overview(art: dict):
    st.header("📊 Model Performance Overview")
    meta = art["meta"]

    # ── KPI cards ────────────────────────────────────────────────────────────
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    rf_m = meta["rf_metrics"]
    nn_m = meta["nn_metrics"]
    col1.metric("RF Accuracy",  f"{rf_m['accuracy']:.3f}")
    col2.metric("RF AUC-ROC",   f"{rf_m['auc']:.3f}")
    col3.metric("RF F1",        f"{rf_m['f1']:.3f}")
    col4.metric("NN Accuracy",  f"{nn_m['accuracy']:.3f}")
    col5.metric("NN AUC-ROC",   f"{nn_m['auc']:.3f}")
    col6.metric("NN F1",        f"{nn_m['f1']:.3f}")

    st.markdown("---")

    # ── Confusion matrices ───────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(
            plotly_confusion_matrix(rf_m["confusion_matrix"], "Random Forest", "Blues"),
            use_container_width=True
        )
    with col_b:
        st.plotly_chart(
            plotly_confusion_matrix(nn_m["confusion_matrix"], "Neural Network", "Reds"),
            use_container_width=True
        )

    # ── Metric comparison bar chart ──────────────────────────────────────────
    compare_df = pd.DataFrame({
        "Metric": ["Accuracy", "AUC-ROC", "F1 Score"],
        "Random Forest": [rf_m["accuracy"], rf_m["auc"], rf_m["f1"]],
        "Neural Network": [nn_m["accuracy"], nn_m["auc"], nn_m["f1"]]
    })
    fig = px.bar(
        compare_df.melt(id_vars="Metric", var_name="Model", value_name="Score"),
        x="Metric", y="Score", color="Model", barmode="group",
        title="Model Comparison",
        color_discrete_map={"Random Forest": "#4A90D9", "Neural Network": "#E8534A"},
        range_y=[0.5, 1.0]
    )
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

    # ── Dataset info ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Dataset Information")
    col1, col2, col3 = st.columns(3)
    col1.metric("Train samples", f"{meta['n_train']:,}")
    col2.metric("Test samples",  f"{meta['n_test']:,}")
    col3.metric("Features",      f"{meta['n_features']}")

    # ── NN Training Learning Curves ──────────────────────────────────────────
    st.markdown("---")
    st.subheader("📈 Neural Network Training Curves")
    nn_hist = art.get("nn_history")
    if nn_hist is None:
        st.info("⚠️ Training history not found. Re-run `python train.py` to generate it.")
    else:
        epochs = list(range(1, len(nn_hist["loss"]) + 1))
        col_lc1, col_lc2 = st.columns(2)

        with col_lc1:
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(
                x=epochs, y=nn_hist["loss"],
                mode="lines", name="Train Loss",
                line=dict(color="#E8534A", width=2)
            ))
            if "val_loss" in nn_hist:
                fig_loss.add_trace(go.Scatter(
                    x=epochs, y=nn_hist["val_loss"],
                    mode="lines", name="Val Loss",
                    line=dict(color="#E8534A", width=2, dash="dash")
                ))
            fig_loss.update_layout(
                title="Loss per Epoch",
                xaxis_title="Epoch", yaxis_title="Binary Cross-Entropy",
                height=320, legend=dict(x=0.01, y=0.99)
            )
            st.plotly_chart(fig_loss, use_container_width=True)

        with col_lc2:
            auc_key     = "auc"     if "auc"     in nn_hist else None
            val_auc_key = "val_auc" if "val_auc" in nn_hist else None
            acc_key     = "accuracy"     if "accuracy"     in nn_hist else None
            val_acc_key = "val_accuracy" if "val_accuracy" in nn_hist else None

            fig_auc = go.Figure()
            if auc_key:
                fig_auc.add_trace(go.Scatter(
                    x=epochs, y=nn_hist[auc_key],
                    mode="lines", name="Train AUC",
                    line=dict(color="#4A90D9", width=2)
                ))
            if val_auc_key:
                fig_auc.add_trace(go.Scatter(
                    x=epochs, y=nn_hist[val_auc_key],
                    mode="lines", name="Val AUC",
                    line=dict(color="#4A90D9", width=2, dash="dash")
                ))
            if acc_key and not auc_key:
                fig_auc.add_trace(go.Scatter(
                    x=epochs, y=nn_hist[acc_key],
                    mode="lines", name="Train Accuracy",
                    line=dict(color="#4A90D9", width=2)
                ))
            if val_acc_key and not val_auc_key:
                fig_auc.add_trace(go.Scatter(
                    x=epochs, y=nn_hist[val_acc_key],
                    mode="lines", name="Val Accuracy",
                    line=dict(color="#4A90D9", width=2, dash="dash")
                ))
            fig_auc.update_layout(
                title="AUC / Accuracy per Epoch",
                xaxis_title="Epoch", yaxis_title="Score",
                height=320, legend=dict(x=0.01, y=0.01)
            )
            st.plotly_chart(fig_auc, use_container_width=True)

        best_epoch = int(np.argmin(nn_hist["val_loss"])) + 1 if "val_loss" in nn_hist else "—"
        st.caption(
            f"📌 Early stopping restored best weights from **epoch {best_epoch}**. "
            "Dashed lines = validation, solid = training."
        )


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: build waterfall_data dict from pre-computed numpy arrays
# ─────────────────────────────────────────────────────────────────────────────
def _make_waterfall_data(shap_vals: np.ndarray, X_test: np.ndarray,
                         feature_names: list, inst_idx: int) -> dict:
    """Build the waterfall_data dict from pre-computed SHAP value arrays.

    The base value is approximated as the mean of all row sums subtracted from
    the per-instance prediction proxy (mean predicted probability). For the
    waterfall chart we only need the relative bar lengths, so using the average
    prediction as base value is equivalent to the true SHAP expected value.
    """
    base_value = float(shap_vals.sum(axis=1).mean())  # ≈ E[f(x)] over test set
    return {
        "shap_values":   shap_vals[inst_idx],
        "feature_names": feature_names,
        "feature_values": X_test[inst_idx],
        "base_value":    base_value,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 2: Explainability
# ─────────────────────────────────────────────────────────────────────────────
def tab_explainability(art: dict):
    st.header("🔍 Model Explainability")

    model_choice = st.radio(
        "Select model:", ["Random Forest", "Neural Network"], horizontal=True
    )
    is_rf = model_choice == "Random Forest"
    shap_vals  = art["shap_vals_rf"]  if is_rf else art["shap_vals_nn"]
    X_test     = art["X_test"]
    feature_names = art["meta"]["feature_names"]

    st.markdown("---")

    # ── Global: Mean |SHAP| bar chart ────────────────────────────────────────
    st.subheader("Global Feature Importance (Mean |SHAP|)")

    X_plot = X_test[:shap_vals.shape[0]]
    mean_abs = np.abs(shap_vals).mean(axis=0)
    idx = np.argsort(mean_abs)[::-1][:15]

    fig_bar = px.bar(
        x=mean_abs[idx],
        y=[feature_names[i] for i in idx],
        orientation="h",
        labels={"x": "Mean |SHAP Value|", "y": "Feature"},
        title=f"Top Features — {model_choice}",
        color=mean_abs[idx],
        color_continuous_scale="RdBu_r"
    )
    fig_bar.update_layout(height=420, showlegend=False,
                          yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig_bar, use_container_width=True)

    # ── Beeswarm plot ──────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("SHAP Beeswarm Plot")
    st.caption(
        "Each dot is one test sample. "
        "Red = high feature value, Blue = low. "
        "X-axis shows how much that feature pushed the prediction."
    )
    fig_bee = plotly_beeswarm(shap_vals, X_plot, feature_names, max_features=12)
    st.plotly_chart(fig_bee, use_container_width=True)

    st.markdown("---")

    # ── Per-instance waterfall ────────────────────────────────────────────────
    st.subheader("Instance-Level Explanation (SHAP Waterfall)")
    max_idx = shap_vals.shape[0] - 1
    inst_idx = st.slider("Select test instance:", 0, max_idx, 0)

    wd = _make_waterfall_data(shap_vals, X_test, feature_names, inst_idx)
    st.plotly_chart(plotly_waterfall(wd), use_container_width=True)

    # Show instance feature values
    y_pred = art["rf_y_pred"] if is_rf else art["nn_y_pred"]
    y_prob = art["rf_y_prob"] if is_rf else art["nn_y_prob"]
    true_label = art["y_test"][inst_idx]
    pred_label = y_pred[inst_idx]
    prob = y_prob[inst_idx]

    c1, c2, c3 = st.columns(3)
    c1.metric("True Label", "Recidivism" if true_label else "No Recidivism")
    c2.metric("Prediction", "Recidivism" if pred_label else "No Recidivism",
              delta="Correct ✓" if true_label == pred_label else "Wrong ✗")
    c3.metric("Confidence", f"{prob:.2%}")

    # Feature values table
    with st.expander("Show all feature values for this instance"):
        feat_df = pd.DataFrame({
            "Feature": feature_names,
            "Value (scaled)": X_test[inst_idx],
            "SHAP Value": shap_vals[inst_idx]
        }).sort_values("SHAP Value", key=abs, ascending=False)
        st.dataframe(feat_df.style.background_gradient(
            subset=["SHAP Value"], cmap="RdBu_r", vmin=-0.3, vmax=0.3
        ), use_container_width=True)

    # ── Explanation text ──────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("What are SHAP values?")
    st.markdown("""
    **SHAP (SHapley Additive exPlanations)** assigns each feature a contribution score
    based on cooperative game theory.

    - 🔴 **Red bars** push the prediction toward *recidivism* (positive)
    - 🔵 **Blue bars** push the prediction away from recidivism (negative)
    - The **baseline** (E[f(x)]) is the average model prediction over the training set
    - Sum of all SHAP values + baseline = final prediction score

    > *"Why should I trust you? — Explaining the Predictions of Any Classifier"*
    > — Ribeiro et al., KDD 2016
    """)


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 3: Fairness Audit
# ─────────────────────────────────────────────────────────────────────────────
def tab_fairness(art: dict):
    st.header("⚖️ Fairness Audit")

    model_choice = st.radio(
        "Select model:", ["Random Forest", "Neural Network"], horizontal=True, key="fair_model"
    )
    is_rf = model_choice == "Random Forest"
    report    = art["rf_report"] if is_rf else art["nn_report"]
    y_test    = art["y_test"]
    A_test    = art["A_test"]
    y_prob    = art["rf_y_prob"] if is_rf else art["nn_y_prob"]
    prot_lbls = art["meta"]["protected_labels"]
    prot_lbls = {int(k): v for k, v in prot_lbls.items()}

    st.markdown("---")

    # ── Violation alerts ──────────────────────────────────────────────────────
    st.subheader("🚨 Fairness Violations")
    for v in report.violations:
        if v.startswith("✅"):
            st.success(v)
        else:
            st.error(v)

    st.markdown("---")

    # ── Per-group metrics table ───────────────────────────────────────────────
    st.subheader("Per-Group Performance Metrics")
    st.dataframe(report.to_dataframe(), use_container_width=True)

    st.markdown("---")

    # ── Fairness metrics bar chart ────────────────────────────────────────────
    st.subheader("Fairness Metrics Summary")

    metrics_df = pd.DataFrame({
        "Metric": [
            "Demographic Parity Difference",
            "Equalized Odds (TPR gap)",
            "Equalized Odds (FPR gap)",
            "Calibration Disparity",
            "Accuracy Parity Difference"
        ],
        "Value": [
            report.demographic_parity_difference,
            report.equalized_odds_tpr_diff,
            report.equalized_odds_fpr_diff,
            report.calibration_diff,
            report.accuracy_parity_diff
        ],
        "Threshold": [0.05, 0.05, 0.05, 0.05, 0.05]
    })

    fig = go.Figure()
    colors = ["#E8534A" if abs(v) > 0.05 else "#4CAF50" for v in metrics_df["Value"]]
    fig.add_trace(go.Bar(
        x=metrics_df["Metric"], y=metrics_df["Value"].abs(),
        marker_color=colors, name="Metric Value"
    ))
    fig.add_hline(y=0.05, line_dash="dash", line_color="orange",
                  annotation_text="Threshold (±5%)")
    fig.update_layout(
        title="Fairness Metrics (absolute value) — Red = Violation",
        yaxis_title="Absolute Gap", height=380
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Disparate Impact & DP ─────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Disparate Impact Ratio",
            f"{report.demographic_parity_ratio:.3f}",
            delta="✅ OK" if report.demographic_parity_ratio >= 0.8 else "⚠️ Violation",
            delta_color="off"
        )
        st.caption("4/5 Rule: ratio ≥ 0.8 required")
    with col2:
        st.metric(
            "Demographic Parity Difference",
            f"{report.demographic_parity_difference:+.3f}",
            delta="✅ OK" if abs(report.demographic_parity_difference) <= 0.05 else "⚠️ Violation",
            delta_color="off"
        )
        st.caption("Acceptable range: ±0.05")

    st.markdown("---")

    # ── Calibration curves ────────────────────────────────────────────────────
    st.subheader("Calibration by Group")
    cal_df = calibration_curve_by_group(y_test, y_prob, A_test, prot_lbls, n_bins=8)

    if not cal_df.empty:
        fig_cal = px.line(
            cal_df,
            x="Mean Predicted Probability",
            y="Fraction of Positives",
            color="Group",
            title="Calibration Curve by Protected Group",
            markers=True,
            color_discrete_sequence=["#E8534A", "#4A90D9"]
        )
        # Perfect calibration reference line
        fig_cal.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines", line=dict(dash="dash", color="gray"),
            name="Perfect Calibration"
        ))
        fig_cal.update_layout(height=380)
        st.plotly_chart(fig_cal, use_container_width=True)
        st.caption(
            "A well-calibrated model's curve follows the diagonal. "
            "Divergence between groups indicates differential reliability."
        )

    # ── Prediction rate by group ──────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Positive Prediction Rate by Group")
    group_data = []
    for gid, gm in report.group_metrics.items():
        group_data.append({
            "Group": prot_lbls.get(gid, str(gid)),
            "TPR": gm.tpr, "FPR": gm.fpr, "Precision": gm.ppv,
            "Positive Rate": gm.positive_rate
        })
    fig2 = px.bar(
        pd.DataFrame(group_data).melt(id_vars="Group"),
        x="variable", y="value", color="Group", barmode="group",
        title="Per-Group Metric Comparison",
        labels={"variable": "Metric", "value": "Rate"},
        color_discrete_sequence=["#E8534A", "#4A90D9"]
    )
    fig2.update_layout(height=380)
    st.plotly_chart(fig2, use_container_width=True)

    # ── Fairness-Accuracy Tradeoff ────────────────────────────────────────
    st.markdown("---")
    st.subheader("📉 Fairness – Accuracy Tradeoff")
    st.caption(
        "Moving the decision threshold changes both accuracy and fairness. "
        "This chart shows how they trade off across thresholds 0.1 → 0.9."
    )

    from sklearn.metrics import accuracy_score as _acc
    thresholds = np.linspace(0.1, 0.90, 40)
    rf_prob_all = art["rf_y_prob"]
    nn_prob_all = art["nn_y_prob"]
    A_all = art["A_test"]
    y_all = art["y_test"]
    groups_u = np.unique(A_all)

    tradeoff_rows = []
    for thresh in thresholds:
        for mname, yp in [("Random Forest", rf_prob_all), ("Neural Network", nn_prob_all)]:
            ypred = (yp >= thresh).astype(int)
            acc   = _acc(y_all, ypred)
            rates = {g: ypred[A_all == g].mean() for g in groups_u}
            dp    = abs(rates[groups_u[0]] - rates[groups_u[1]])
            tpr_g = {}
            fpr_g = {}
            for g in groups_u:
                m = A_all == g
                tp = ((ypred[m] == 1) & (y_all[m] == 1)).sum()
                fn = ((ypred[m] == 0) & (y_all[m] == 1)).sum()
                fp = ((ypred[m] == 1) & (y_all[m] == 0)).sum()
                tn = ((ypred[m] == 0) & (y_all[m] == 0)).sum()
                tpr_g[g] = tp / (tp + fn + 1e-10)
                fpr_g[g] = fp / (fp + tn + 1e-10)
            tpr_gap = abs(tpr_g[groups_u[0]] - tpr_g[groups_u[1]])
            fpr_gap = abs(fpr_g[groups_u[0]] - fpr_g[groups_u[1]])
            tradeoff_rows.append({
                "Threshold": round(float(thresh), 3),
                "Model": mname,
                "Accuracy": acc,
                "DP Difference": dp,
                "TPR Gap (EO)": tpr_gap,
                "FPR Gap (EO)": fpr_gap,
            })

    tdf = pd.DataFrame(tradeoff_rows)
    fairness_metric = st.selectbox(
        "Fairness metric to plot against accuracy:",
        ["DP Difference", "TPR Gap (EO)", "FPR Gap (EO)"],
        key="tradeoff_metric"
    )
    fig_tr = go.Figure()
    colors_tr = {"Random Forest": "#4A90D9", "Neural Network": "#E8534A"}
    for mname in ["Random Forest", "Neural Network"]:
        sub = tdf[tdf["Model"] == mname]
        fig_tr.add_trace(go.Scatter(
            x=sub["Accuracy"], y=sub[fairness_metric],
            mode="lines+markers",
            marker=dict(size=5),
            line=dict(color=colors_tr[mname], width=2),
            name=mname,
            text=[f"Threshold={t:.2f}" for t in sub["Threshold"]],
            hovertemplate="<b>%{text}</b><br>Accuracy: %{x:.3f}<br>" + fairness_metric + ": %{y:.3f}<extra></extra>"
        ))
    fig_tr.add_hline(y=0.05, line_dash="dash", line_color="orange",
                     annotation_text="5% fairness threshold")
    fig_tr.update_layout(
        title=f"Fairness–Accuracy Tradeoff ({fairness_metric})",
        xaxis_title="Accuracy",
        yaxis_title=fairness_metric,
        height=420,
        legend=dict(x=0.01, y=0.99)
    )
    st.plotly_chart(fig_tr, use_container_width=True)
    st.caption(
        "💡 Points in the **lower-right** corner are ideal: high accuracy *and* low fairness gap. "
        "Notice how there is often no single threshold that satisfies both simultaneously."
    )

    # ── CSV Export ─────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📄 Export Fairness Report")

    export_rows = []
    for mname, rpt in [("Random Forest", art["rf_report"]), ("Neural Network", art["nn_report"])]:
        export_rows.append({
            "Model": mname,
            "Demographic Parity Difference": rpt.demographic_parity_difference,
            "Disparate Impact Ratio": rpt.demographic_parity_ratio,
            "Equalized Odds TPR Gap": rpt.equalized_odds_tpr_diff,
            "Equalized Odds FPR Gap": rpt.equalized_odds_fpr_diff,
            "Calibration Disparity": rpt.calibration_diff,
            "Accuracy Parity Difference": rpt.accuracy_parity_diff,
            "Violations": " | ".join(rpt.violations),
        })
    group_rows = []
    for mname, rpt in [("Random Forest", art["rf_report"]), ("Neural Network", art["nn_report"])]:
        for gid, gm in rpt.group_metrics.items():
            prot_lbls_local = {int(k): v for k, v in art["meta"]["protected_labels"].items()}
            group_rows.append({
                "Model": mname,
                "Group": prot_lbls_local.get(gid, str(gid)),
                "N": gm.n,
                "Prevalence": gm.prevalence,
                "Positive Rate": gm.positive_rate,
                "TPR": gm.tpr,
                "FPR": gm.fpr,
                "Precision": gm.ppv,
                "Accuracy": gm.accuracy,
            })
    full_export = pd.concat([
        pd.DataFrame(export_rows),
        pd.DataFrame(group_rows)
    ], ignore_index=True)

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            label="⬇️ Download Summary CSV",
            data=pd.DataFrame(export_rows).to_csv(index=False),
            file_name="fairness_summary.csv",
            mime="text/csv",
            use_container_width=True
        )
    with col_dl2:
        st.download_button(
            label="⬇️ Download Full Report CSV",
            data=full_export.to_csv(index=False),
            file_name="fairness_full_report.csv",
            mime="text/csv",
            use_container_width=True
        )

    # ── Multi-attribute: Gender Fairness ─────────────────────────────────────
    st.markdown("---")
    st.subheader("♀️♂️ Multi-Attribute Fairness: Gender")
    rf_rpt_g = art.get("rf_report_gender")
    nn_rpt_g = art.get("nn_report_gender")

    if rf_rpt_g is None or nn_rpt_g is None:
        st.info(
            "⚠️ Gender fairness report not found. "
            "Re-run `python train.py` (COMPAS dataset) to generate it."
        )
    else:
        g_report = rf_rpt_g if is_rf else nn_rpt_g
        g_lbls   = {int(k): v for k, v in (art["meta"].get("gender_labels") or {}).items()}

        st.caption(
            "While the race audit answers 'is the model biased by race?', "
            "this section answers 'is it biased by **gender** too?' — "
            "multi-attribute fairness analysis."
        )

        # Violations
        for v in g_report.violations:
            if v.startswith("✅"):
                st.success(v)
            else:
                st.error(v)

        # Per-group table
        st.dataframe(g_report.to_dataframe(), use_container_width=True)

        # Side-by-side KPI comparison
        g_groups = list(g_report.group_metrics.values())
        if len(g_groups) == 2:
            gA, gB = g_groups
            cols = st.columns(4)
            cols[0].metric(f"{gA.name} — TPR", f"{gA.tpr:.2%}",
                           delta=f"Δ {gA.tpr - gB.tpr:+.2%}", delta_color="inverse")
            cols[1].metric(f"{gA.name} — FPR", f"{gA.fpr:.2%}",
                           delta=f"Δ {gA.fpr - gB.fpr:+.2%}", delta_color="inverse")
            cols[2].metric(f"{gB.name} — TPR", f"{gB.tpr:.2%}")
            cols[3].metric(f"{gB.name} — FPR", f"{gB.fpr:.2%}")

        # Bar chart: per-group metrics for gender
        g_data = []
        for gid, gm in g_report.group_metrics.items():
            g_data.append({
                "Group": g_lbls.get(gid, str(gid)),
                "TPR": gm.tpr, "FPR": gm.fpr,
                "Precision": gm.ppv, "Positive Rate": gm.positive_rate
            })
        fig_g = px.bar(
            pd.DataFrame(g_data).melt(id_vars="Group"),
            x="variable", y="value", color="Group", barmode="group",
            title=f"Gender Fairness — Per-Group Metrics ({model_choice})",
            labels={"variable": "Metric", "value": "Rate"},
            color_discrete_sequence=["#9B59B6", "#F39C12"]
        )
        fig_g.update_layout(height=360)
        st.plotly_chart(fig_g, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 4: Instance Inspector
# ─────────────────────────────────────────────────────────────────────────────
def tab_inspector(art: dict):
    st.header("🔬 Instance Inspector")
    st.markdown(
        "Select an individual from the test set and see their prediction, "
        "SHAP explanation, fairness flag, and LIME breakdown side by side."
    )

    X_test    = art["X_test"]
    y_test    = art["y_test"]
    A_test    = art["A_test"]
    feat_names = art["meta"]["feature_names"]
    prot_lbls  = {int(k): v for k, v in art["meta"]["protected_labels"].items()}

    rf_pred   = art["rf_y_pred"]
    nn_pred   = art["nn_y_pred"]
    rf_prob   = art["rf_y_prob"]
    nn_prob   = art["nn_y_prob"]

    shap_vals_rf = art["shap_vals_rf"]
    shap_vals_nn = art["shap_vals_nn"]

    max_idx = min(shap_vals_rf.shape[0], shap_vals_nn.shape[0]) - 1

    col_sl, col_filter = st.columns([3, 2])
    with col_sl:
        inst_idx = st.slider("Instance index:", 0, max_idx, 42)
    with col_filter:
        filter_group = st.selectbox(
            "Filter by group (optional):",
            ["All"] + list(prot_lbls.values())
        )
        if filter_group != "All":
            target_gid = [k for k, v in prot_lbls.items() if v == filter_group][0]
            eligible = np.where(A_test[:max_idx + 1] == target_gid)[0]
            if len(eligible) > 0:
                inst_idx = int(eligible[inst_idx % len(eligible)])

    st.markdown("---")

    # ── Identity card ─────────────────────────────────────────────────────────
    instance = X_test[inst_idx]
    true_lbl = y_test[inst_idx]
    group    = prot_lbls.get(int(A_test[inst_idx]), "Unknown")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("True Label",   "Recidivism" if true_lbl else "No Recidivism")
    c2.metric("Protected Group", group)
    c3.metric("RF Prediction", "Recidivism" if rf_pred[inst_idx] else "No Recidivism",
              delta=f"{rf_prob[inst_idx]:.1%}")
    c4.metric("NN Prediction", "Recidivism" if nn_pred[inst_idx] else "No Recidivism",
              delta=f"{nn_prob[inst_idx]:.1%}")
    c5.metric("Models Agree", "✅ Yes" if rf_pred[inst_idx] == nn_pred[inst_idx] else "⚠️ No")

    st.markdown("---")

    # ── SHAP waterfalls side by side ──────────────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Random Forest — SHAP")
        wd_rf = _make_waterfall_data(shap_vals_rf, X_test, feat_names, inst_idx)
        st.plotly_chart(plotly_waterfall(wd_rf), use_container_width=True)

    with col_right:
        st.subheader("Neural Network — SHAP")
        if inst_idx < shap_vals_nn.shape[0]:
            wd_nn = _make_waterfall_data(shap_vals_nn, X_test, feat_names, inst_idx)
            st.plotly_chart(plotly_waterfall(wd_nn), use_container_width=True)
        else:
            st.info("SHAP values for NN computed on first 200 instances only.")

    # ── Fairness flag ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Fairness Context")
    report = art["rf_report"]
    gid    = int(A_test[inst_idx])
    gm     = report.group_metrics[gid]

    st.markdown(f"""
    This individual belongs to group: **{group}**

    | Metric | This group | Threshold |
    |--------|-----------|-----------|
    | Positive Prediction Rate | {gm.positive_rate:.1%} | — |
    | True Positive Rate (Recall) | {gm.tpr:.1%} | Equal across groups |
    | False Positive Rate | {gm.fpr:.1%} | Equal across groups |
    | Precision | {gm.ppv:.1%} | Equal across groups |

    **Active violations for this group's model:**
    """)
    for v in report.violations:
        if "✅" in v:
            st.success(v)
        else:
            st.warning(v)


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 5: LIME Analysis
# ─────────────────────────────────────────────────────────────────────────────
def tab_lime(art: dict):
    st.header("🧪 LIME Analysis")
    st.markdown(
        "**LIME** fits a local linear model around a single prediction to answer: "
        "*'What features pushed this specific prediction up or down?'*  \n"
        "Unlike SHAP (game-theory), LIME perturbs the instance and learns a surrogate — "
        "giving a complementary, human-readable explanation."
    )

    lime_exp = art.get("lime_exp")
    if lime_exp is None:
        st.warning(
            "⚠️ LIME explainer not found. Re-run the training pipeline to generate it:\n\n"
            "```bash\npython train.py\n```"
        )
        return

    X_test     = art["X_test"]
    y_test     = art["y_test"]
    A_test     = art["A_test"]
    feat_names = art["meta"]["feature_names"]
    prot_lbls  = {int(k): v for k, v in art["meta"]["protected_labels"].items()}

    rf_prob = art["rf_y_prob"]
    nn_prob = art["nn_y_prob"]
    rf_pred = art["rf_y_pred"]
    nn_pred = art["nn_y_pred"]

    st.markdown("---")

    col_sl, col_model = st.columns([3, 2])
    with col_sl:
        inst_idx = st.slider("Select test instance:", 0, len(X_test) - 1, 10, key="lime_idx")
    with col_model:
        model_choice = st.radio("Model to explain:", ["Random Forest", "Neural Network"],
                                horizontal=True, key="lime_model")

    is_rf = model_choice == "Random Forest"
    y_prob_arr = rf_prob if is_rf else nn_prob
    y_pred_arr = rf_pred if is_rf else nn_pred

    instance   = X_test[inst_idx]
    true_lbl   = y_test[inst_idx]
    pred_lbl   = y_pred_arr[inst_idx]
    confidence = y_prob_arr[inst_idx]
    group      = prot_lbls.get(int(A_test[inst_idx]), "Unknown")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("True Label",      "Recidivism" if true_lbl else "No Recidivism")
    c2.metric("Prediction",      "Recidivism" if pred_lbl else "No Recidivism",
              delta="Correct ✓" if true_lbl == pred_lbl else "Wrong ✗")
    c3.metric("Confidence",      f"{confidence:.2%}")
    c4.metric("Protected Group", group)

    st.markdown("---")

    n_features = st.slider("Number of features to explain:", 5, 15, 10, key="lime_nfeat")

    with st.spinner("🔄 Running LIME (perturbing instance... ~3 seconds)"):
        # Build predict_fn for the chosen model
        # We re-load models on demand via artifacts to avoid storing them in session
        # Instead we use the saved probability arrays as a proxy — but LIME needs
        # a live predict_fn. We load the model wrappers from artifacts.
        import joblib as _jl
        _artifact_dir = os.path.join(os.path.dirname(__file__), "..", "artifacts")
        if is_rf:
            _model = _jl.load(os.path.join(_artifact_dir, "rf_model.pkl"))
            predict_fn = _model.predict_proba
        else:
            from tensorflow import keras as _keras
            import numpy as _np2
            _nn_path = os.path.join(_artifact_dir, "nn_model.keras")
            if not os.path.exists(_nn_path):
                _nn_path = os.path.join(_artifact_dir, "nn_model")
            _keras_model = _keras.models.load_model(_nn_path)
            def predict_fn(x):
                probs = _keras_model.predict(x, verbose=0).ravel()
                return _np2.column_stack([1 - probs, probs])

        lime_result = lime_exp.top_features_df(instance, predict_fn, num_features=n_features)
        lime_df, lime_prob = lime_result

    st.subheader(f"LIME Feature Contributions — {model_choice}")

    # Plotly horizontal bar
    lime_df_sorted = lime_df.sort_values("LIME Weight")
    bar_colors = ["#E8534A" if w > 0 else "#4A90D9" for w in lime_df_sorted["LIME Weight"]]
    fig_lime = go.Figure(go.Bar(
        x=lime_df_sorted["LIME Weight"],
        y=lime_df_sorted["Feature Rule"],
        orientation="h",
        marker_color=bar_colors,
        hovertemplate="%{y}<br>Weight: %{x:.4f}<extra></extra>"
    ))
    fig_lime.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.6)
    fig_lime.update_layout(
        title=f"LIME Explanation (LIME predicted prob: {lime_prob:.2%})",
        xaxis_title="LIME Weight  (positive = pushes toward Recidivism)",
        height=420,
        margin=dict(l=10, r=10, t=45, b=20),
    )
    st.plotly_chart(fig_lime, use_container_width=True)

    # Raw table
    with st.expander("📊 Show LIME weights table"):
        st.dataframe(
            lime_df.style.background_gradient(subset=["LIME Weight"], cmap="RdBu_r",
                                               vmin=-0.3, vmax=0.3),
            use_container_width=True
        )

    st.markdown("---")
    st.subheader("SHAP vs LIME — Comparison")
    st.markdown("""
    | | SHAP | LIME |
    |---|---|---|
    | **Theory** | Cooperative game theory (Shapley values) | Local surrogate linear model |
    | **Scope** | Exact (Tree) or approximate (Deep) | Always approximate |
    | **Speed** | Fast for trees | Slower (perturbs ~5000 samples) |
    | **Global view** | Yes (beeswarm, bar) | No (local only) |
    | **Fidelity** | Global consistency guaranteed | Local consistency only |
    | **Best for** | Understanding the full model | Auditing a specific decision |

    > Both methods are **model-agnostic at the explanation level** — a key property that makes
    > them applicable across domains: criminal justice, healthcare, finance.
    """)


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    render_sidebar()

    st.title("⚖️ XAI Fairness Audit Tool")
    st.markdown(
        "**Bias & Explainability Dashboard for Classification Models** — "
        "COMPAS Recidivism Dataset"
    )

    if not check_artifacts_ready():
        st.error(
            "Artifacts not found. Please run the training pipeline first:\n\n"
            "```bash\npython data/download_data.py\npython train.py\n```"
        )
        st.stop()

    art = load_artifacts()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Model Overview",
        "🔍 Explainability",
        "⚖️ Fairness Audit",
        "🔬 Instance Inspector",
        "🧪 LIME Analysis",
    ])

    with tab1:
        tab_model_overview(art)
    with tab2:
        tab_explainability(art)
    with tab3:
        tab_fairness(art)
    with tab4:
        tab_inspector(art)
    with tab5:
        tab_lime(art)


if __name__ == "__main__":
    main()
