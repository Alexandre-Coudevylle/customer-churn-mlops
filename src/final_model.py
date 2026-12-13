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


if __name__ == "__main__":
    setup_mlflow()
    best = {name: best_trial_of(name) for name in STUDIES}
    cols = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    table = pd.DataFrame({n: [r[f"metrics.{c}"] for c in cols] for n, r in best.items()},
                         index=cols)
    print("Comparaison sur la validation :\n", table.round(4))

    # a. Meilleure configuration (F1 de validation)
    winner = max(best, key=lambda n: best[n]["metrics.f1_score"])
    run = best[winner]
    print(f"\nGagnant : {winner}, {run['tags.mlflow.runName']}")
    model = clone(mlflow.sklearn.load_model(f"runs:/{run.run_id}/model"))

    # b. Réentraînement sur train + validation
    X_train, X_val, X_test, y_train, y_val, y_test = get_splits()
    model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))

    with mlflow.start_run(run_name="final_model"):
        # c. et d. Évaluation sur le test, jamais utilisé auparavant
        metrics = compute_metrics(model, X_test, y_test)
        params = model.named_steps["classifier"].get_params()
        mlflow.log_params(params)
        mlflow.set_tags({"source_study": winner, "source_run_id": run.run_id})
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        log_plots(model, X_test, y_test)
        info = mlflow.sklearn.log_model(model, name="model",
                                        serialization_format="cloudpickle")
    print("\nMétriques sur le test :", {k: round(v, 4) for k, v in metrics.items()})

    # e. Enregistrement dans le registre MLflow
    version = mlflow.register_model(model_uri=info.model_uri, name=MODEL_NAME)
    print(f"Modèle enregistré : {MODEL_NAME}, version {version.version}")