# ⚖️ XAI Fairness Audit Tool
### Bias & Explainability Dashboard for Classification Models

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> An end-to-end auditing framework that answers two critical questions about any classification model:  
> **"Why did you make this prediction?"** and **"Are you fair to everyone?"**

---

## 🎯 Motivation

Machine learning models are increasingly used in high-stakes decisions — criminal justice, hiring, lending. Yet most are black boxes. This tool combines **post-hoc explainability** (SHAP, LIME) with **algorithmic fairness metrics** (Demographic Parity, Equalized Odds) into a single interactive audit dashboard.

**Benchmark dataset:** COMPAS Recidivism Dataset — a real-world case where an algorithmic tool was found to exhibit racial bias, making it the canonical stress test for fairness-aware ML.

---

## 🏗️ Architecture

```
xai-fairness-audit/
├── data/
│   └── download_data.py         # Auto-downloads COMPAS & Adult Income datasets
├── src/
│   ├── data_loader.py            # Preprocessing pipeline
│   ├── models/
│   │   ├── neural_network.py     # MLP Classifier (TensorFlow/Keras)
│   │   └── random_forest.py      # RF Classifier (scikit-learn)
│   ├── explainability/
│   │   ├── shap_explainer.py     # SHAP TreeExplainer & DeepExplainer
│   │   └── lime_explainer.py     # LIME TabularExplainer
│   └── fairness/
│       └── metrics.py            # Demographic Parity, Equalized Odds, etc.
├── app/
│   └── dashboard.py              # Streamlit interactive dashboard
├── train.py                      # Model training & artifact saving
└── requirements.txt
```

---

## 📊 Dashboard Features

| Tab | What You See |
|-----|-------------|
| **📊 Model Overview** | Accuracy, F1, AUC-ROC comparison (NN vs RF), confusion matrices |
| **🔍 Explainability** | SHAP bar chart, **Beeswarm plot** (all samples × features), SHAP waterfall (per instance) |
| **⚖️ Fairness Audit** | Disparate Impact, Demographic Parity, Equalized Odds, Calibration, **Fairness–Accuracy Tradeoff**, **CSV Export** |
| **🔬 Instance Inspector** | Pick any individual → both models' prediction + SHAP waterfalls side-by-side + fairness flag |
| **🧪 LIME Analysis** | Interactive LIME explanation for any instance × any model, SHAP vs LIME methodology comparison |

---

## ⚙️ Quickstart

```bash
# 1. Clone and setup
git clone https://github.com/yourusername/xai-fairness-audit
cd xai-fairness-audit
pip install -r requirements.txt

# 2. Download data
python data/download_data.py

# 3. Train models (saves ALL artifacts including LIME explainer)
python train.py

# 4. Launch dashboard
streamlit run app/dashboard.py
```

> **Optional:** Switch to Adult Income dataset with `python train.py --dataset adult`

---

## 🔬 Fairness Metrics Explained

| Metric | Definition | Ideal Value |
|--------|-----------|-------------|
| **Demographic Parity Difference** | P(Ŷ=1 \| A=0) − P(Ŷ=1 \| A=1) | 0 |
| **Equalized Odds (TPR gap)** | TPR difference across groups | 0 |
| **Equalized Odds (FPR gap)** | FPR difference across groups | 0 |
| **Disparate Impact Ratio** | P(Ŷ=1 \| A=1) / P(Ŷ=1 \| A=0) | 1.0 (≥0.8 threshold) |
| **Calibration** | Does P(Y=1\|score=s) match across groups? | Equal curves |

---

## 📈 Key Findings (COMPAS Benchmark)

- Both Neural Network and Random Forest reproduce the racial bias present in COMPAS labels
- SHAP values reveal that **race-correlated features** (prior counts, charge degree) drive predictions even when race is excluded
- Equalized Odds violation: False Positive Rate gap of **~15–18%** between Black and White defendants
- Demographic Parity Difference: **~20%** — far exceeding the ±5% acceptable threshold

---

## 🧠 Explainability Methods

**SHAP (SHapley Additive exPlanations)**  
- Based on cooperative game theory — each feature gets a "contribution score"  
- Model-agnostic but with fast exact solvers for trees (`TreeExplainer`) and neural nets (`DeepExplainer`)  
- Global view: which features matter most overall?  
- Local view: why did the model predict X for *this person*?

**LIME (Local Interpretable Model-agnostic Explanations)**  
- Fits a simple linear model locally around each prediction  
- Answers: "What would change this specific prediction?"  
- Complements SHAP by providing a different lens on the same prediction

---

## 🤝 Related Work

This project builds on the methodology introduced by:
- Ribeiro et al. (2016) — *"Why Should I Trust You?" Explaining the Predictions of Any Classifier* (LIME)
- Lundberg & Lee (2017) — *A Unified Approach to Interpreting Model Predictions* (SHAP)
- Hardt et al. (2016) — *Equality of Opportunity in Supervised Learning* (Equalized Odds)
- Chouldechova (2017) — *Fair Prediction with Disparate Impact: A Study of Bias in Recidivism Prediction*

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.
