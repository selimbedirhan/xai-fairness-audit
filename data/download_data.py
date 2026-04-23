"""
data/download_data.py
Downloads COMPAS Recidivism dataset and Adult Income dataset.
Both are public benchmark datasets for fairness research.
"""

import os
import requests
import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

DATASETS = {
    "compas": {
        "url": "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv",
        "filename": "compas.csv",
        "description": "ProPublica COMPAS Recidivism Dataset"
    },
    "adult": {
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
        "filename": "adult.csv",
        "description": "UCI Adult Income Dataset"
    }
}

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"
]


def download_compas():
    info = DATASETS["compas"]
    out_path = os.path.join(DATA_DIR, info["filename"])
    if os.path.exists(out_path):
        print(f"[SKIP] {info['description']} already exists.")
        return
    print(f"[DOWNLOAD] {info['description']}...")
    response = requests.get(info["url"], timeout=30)
    response.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(response.content)
    print(f"[OK] Saved to {out_path}")


def download_adult():
    info = DATASETS["adult"]
    out_path = os.path.join(DATA_DIR, info["filename"])
    if os.path.exists(out_path):
        print(f"[SKIP] {info['description']} already exists.")
        return
    print(f"[DOWNLOAD] {info['description']}...")
    response = requests.get(info["url"], timeout=30)
    response.raise_for_status()
    # UCI Adult has no header
    df = pd.read_csv(
        pd.io.common.StringIO(response.text),
        header=None,
        names=ADULT_COLUMNS,
        skipinitialspace=True
    )
    df.to_csv(out_path, index=False)
    print(f"[OK] Saved to {out_path}")


if __name__ == "__main__":
    download_compas()
    download_adult()
    print("\nAll datasets ready. Run `python train.py` next.")
