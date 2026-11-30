"""Préparation des données, commune aux deux membres du binôme."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_raw():
    """Charge le CSV (le télécharge au premier lancement)."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(exist_ok=True)
        pd.read_csv(DATA_URL).to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)

def load_clean():
    df = load_raw().drop(columns="customerID")
    # TotalCharges est lu comme du texte : 11 valeurs vides (clients avec tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    return df

def get_splits():
    """Découpage stratifié 60 % train / 20 % validation / 20 % test."""
    df = load_clean()
    X, y = df.drop(columns="Churn"), df["Churn"]
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, stratify=y_trainval,
        random_state=RANDOM_STATE)
    return X_train, X_val, X_test, y_train, y_val, y_test

def build_preprocessor():
    """Normalisation des numériques, one-hot des catégorielles.

    Utilisé dans un Pipeline : il est ajusté uniquement sur les données
    d'entraînement, ce qui évite la fuite de données.
    """
    categorical = [c for c in load_clean().columns if c not in NUMERIC + ["Churn"]]
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical),
    ])