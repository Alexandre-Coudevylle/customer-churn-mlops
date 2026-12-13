"""Sélection de la meilleure configuration, évaluation finale et registre MLflow."""
import mlflow
import pandas as pd
from sklearn.base import clone

from mlflow_utils import EXPERIMENT, compute_metrics, log_plots, setup_mlflow
from preprocessing import get_splits

MODEL_NAME = "telco-churn-best-model"
STUDIES = ["study_RandomForest", "study_LogisticRegression"]


def best_trial_of(study_name):
    """Meilleur child run (F1 validation) de la dernière exécution d'une étude."""
    parents = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string=f"attributes.run_name = '{study_name}' AND attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"], max_results=1)
    if parents.empty:
        raise SystemExit(f"Aucun run '{study_name}' : lancez d'abord les deux optimisations.")
    children = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string=f"tags.mlflow.parentRunId = '{parents.iloc[0].run_id}'",
        order_by=["metrics.f1_score DESC", "metrics.roc_auc DESC"], max_results=1)
    return children.iloc[0]