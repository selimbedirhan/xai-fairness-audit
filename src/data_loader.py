"""
src/data_loader.py
Preprocessing pipeline for COMPAS and Adult Income datasets.
Handles cleaning, encoding, splitting, and protected attribute tracking.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib


# ─────────────────────────────────────────────
#  COMPAS
# ─────────────────────────────────────────────

COMPAS_FEATURES = [
    "age", "juv_fel_count", "juv_misd_count", "juv_other_count",
    "priors_count", "days_b_screening_arrest",
    "c_charge_degree",       # M / F  → 0/1
    "sex",                   # Male/Female → 0/1  (protected)
    "race_binary",           # African-American / Other → 0/1  (protected)
    "age_cat",               # Less than 25 / 25-45 / Greater than 45 → 0/1/2
]
COMPAS_TARGET   = "two_year_recid"
COMPAS_PROTECTED = "race_binary"   # 1 = African-American, 0 = Other


def load_compas(data_dir: str = "data") -> dict:
    """
    Load and preprocess the COMPAS dataset.

    Returns a dict with:
        X_train, X_test       – feature arrays (numpy)
        y_train, y_test       – label arrays
        A_train, A_test       – protected attribute arrays (race_binary)
        feature_names         – list of feature names
        scaler                – fitted StandardScaler
    """
    path = os.path.join(data_dir, "compas.csv")
    df = pd.read_csv(path)

    # ── Standard ProPublica filtering ──────────────────────────────────────
    df = df[
        (df["days_b_screening_arrest"] <= 30)  &
        (df["days_b_screening_arrest"] >= -30) &
        (df["is_recid"] != -1)                 &
        (df["c_charge_degree"] != "O")         &
        (df["score_text"] != "N/A")
    ].copy()

    # ── Encodings ──────────────────────────────────────────────────────────
    df["c_charge_degree"] = (df["c_charge_degree"] == "F").astype(int)
    df["sex"]             = (df["sex"] == "Male").astype(int)
    df["race_binary"]     = (df["race"] == "African-American").astype(int)

    age_map = {"Less than 25": 0, "25 - 45": 1, "Greater than 45": 2}
    df["age_cat"] = df["age_cat"].map(age_map).fillna(1).astype(int)

    df = df.dropna(subset=COMPAS_FEATURES + [COMPAS_TARGET])

    X       = df[COMPAS_FEATURES].values.astype(np.float32)
    y       = df[COMPAS_TARGET].values.astype(int)
    A_race  = df[COMPAS_PROTECTED].values.astype(int)   # race
    A_sex   = df["sex"].values.astype(int)              # gender (secondary attribute)

    # Single split — all arrays share the same row indices
    (
        X_train, X_test,
        y_train, y_test,
        A_train, A_test,
        _, A_test_gender
    ) = train_test_split(
        X, y, A_race, A_sex,
        test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "A_train": A_train, "A_test": A_test,
        "A_test_gender": A_test_gender,
        "feature_names": COMPAS_FEATURES,
        "scaler": scaler,
        "protected_name": COMPAS_PROTECTED,
        "protected_labels": {0: "Non-African-American", 1: "African-American"},
        "gender_labels": {0: "Female", 1: "Male"},
        "dataset_name": "COMPAS Recidivism"
    }

# ─────────────────────────────────────────────
#  Adult Income
# ─────────────────────────────────────────────

ADULT_PROTECTED = "sex_binary"

def load_adult(data_dir: str = "data") -> dict:
    """
    Load and preprocess the UCI Adult Income dataset.
    Protected attribute: sex (male=1, female=0).
    """
    path = os.path.join(data_dir, "adult.csv")
    df = pd.read_csv(path)

    df = df.replace("?", np.nan).dropna()

    # Binary target
    df["income_binary"] = (df["income"].str.strip() == ">50K").astype(int)

    # Protected attribute
    df["sex_binary"] = (df["sex"].str.strip() == "Male").astype(int)

    # Encode categoricals
    cat_cols = ["workclass", "education", "marital_status",
                "occupation", "relationship", "race", "native_country"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    feature_cols = [c for c in df.columns if c not in
                    ["income", "income_binary", "sex", "fnlwgt"]]

    X = df[feature_cols].values.astype(np.float32)
    y = df["income_binary"].values.astype(int)
    A = df[ADULT_PROTECTED].values.astype(int)

    X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
        X, y, A, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "A_train": A_train, "A_test": A_test,
        "feature_names": feature_cols,
        "scaler": scaler,
        "protected_name": ADULT_PROTECTED,
        "protected_labels": {0: "Female", 1: "Male"},
        "dataset_name": "Adult Income"
    }


def save_scaler(scaler, path: str):
    joblib.dump(scaler, path)


def load_scaler(path: str):
    return joblib.load(path)
