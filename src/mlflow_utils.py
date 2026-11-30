"""Configuration MLflow, métriques et artefacts communs."""
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT = "Telco_Customer_Churn_Optuna"


def setup_mlflow():
    mlflow.set_tracking_uri(uri=TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

def compute_metrics(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1_score": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }

def log_plots(model, X, y):
    """Sauvegarde la courbe ROC et la matrice de confusion comme artefacts."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, display in (("roc_curve", RocCurveDisplay),
                              ("confusion_matrix", ConfusionMatrixDisplay)):
            disp = display.from_estimator(model, X, y)
            path = Path(tmp) / f"{name}.png"
            disp.figure_.savefig(path, bbox_inches="tight")
            plt.close(disp.figure_)
            mlflow.log_artifact(str(path))
