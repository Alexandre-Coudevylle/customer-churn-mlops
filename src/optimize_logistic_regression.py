"""Optimisation de la régression logistique avec Optuna, suivie dans MLflow."""
import mlflow
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from mlflow_utils import compute_metrics, log_plots, setup_mlflow
from preprocessing import RANDOM_STATE, build_preprocessor, get_splits

N_TRIALS = 30
STUDY_NAME = "study_LogisticRegression"

# Le jeu de test n'est pas utilisé pendant l'optimisation
X_train, X_val, _, y_train, y_val, _ = get_splits()


def objective(trial):
    # a. Hyperparamètres proposés par Optuna
    params = {
        "C": trial.suggest_float("C", 0.001, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "penalty": "l2",
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,
    }
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        # b. Construction du modèle
        model = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(
                # penalty="l2" est la valeur par défaut (argument déprécié
                # depuis scikit-learn 1.8), on ne le transmet donc pas
                **{k: v for k, v in params.items() if k != "penalty"},
                random_state=RANDOM_STATE)),
        ])
        # c. Entraînement sur Train
        model.fit(X_train, y_train)
        # d. et e. Prédictions et métriques sur la validation
        metrics = compute_metrics(model, X_val, y_val)

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        trial.set_user_attr("metrics", metrics)
    mlflow.log_metric("trial_f1_score", metrics["f1_score"], step=trial.number)
    return metrics["f1_score"]
        mlflow.sklearn.log_model(model, name="model",
                                 serialization_format="cloudpickle")
        log_plots(model, X_val, y_val)
if __name__ == "__main__":
    setup_mlflow()
    with mlflow.start_run(run_name=STUDY_NAME):
        mlflow.set_tag("model_type", "LogisticRegression")
        study = optuna.create_study(
            study_name=STUDY_NAME, direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        study.optimize(objective, n_trials=N_TRIALS)

        # Résumé de l'étude dans le run parent
        best = study.best_trial
        mlflow.log_params({**best.params, "penalty": "l2", "max_iter": 1000})
        mlflow.log_param("best_trial", best.number)
        mlflow.log_metrics({f"best_{k}": v for k, v in best.user_attrs["metrics"].items()})

    print(f"Meilleur trial : {best.number}")
    print(f"Paramètres : {best.params}")
    print(f"Métriques (validation) : {best.user_attrs['metrics']}")

