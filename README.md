# customer-churn-mlops

Prédiction du désabonnement des clients (Customer Churn) sur le dataset Telco Customer Churn, avec GitHub, Optuna et MLflow. Variable cible : `Churn`.

Deux modèles sont optimisés avec Optuna (30 trials chacun, F1-score maximisé) et suivis dans MLflow :
- Random Forest : Alexandre (`src/optimize_random_forest.py`)
- Logistic Regression : Aldric (`src/optimize_logistic_regression.py`)

## Structure du dépôt

| Fichier | Rôle |
|---|---|
| `src/preprocessing.py` | Chargement, nettoyage, découpage train/validation/test, prétraitement |
| `src/eda.py` | Analyse exploratoire des données |
| `src/mlflow_utils.py` | Configuration MLflow, métriques, courbe ROC et matrice de confusion |
| `src/optimize_random_forest.py` | Optimisation Optuna du Random Forest |
| `src/optimize_logistic_regression.py` | Optimisation Optuna de la régression logistique |
| `src/final_model.py` | Choix du meilleur modèle, évaluation sur le test, registre MLflow |

## Installation

```bash
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
```

Le fichier `data/Telco-Customer-Churn.csv` est téléchargé automatiquement au premier lancement (copie publiée par IBM). Le CSV de Kaggle peut aussi être placé dans `data/` sous ce nom.

## Configuration du serveur MLflow

Dans un premier terminal, à la racine du projet. Cette fenêtre doit rester ouverte :

```bash
conda activate mlflow-env
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

- Interface : http://127.0.0.1:5000
- Expérience : `Telco_Customer_Churn_Optuna`
- Les résultats sont stockés dans `mlflow.db` (non versionné) : il faut toujours lancer le serveur depuis le même dossier.
- Les scripts utilisent `mlflow.set_tracking_uri("http://127.0.0.1:5000")` et `mlflow.set_experiment("Telco_Customer_Churn_Optuna")`.

## Reproduction du meilleur modèle

Dans un second terminal, avec le serveur lancé :

```bash
conda activate mlflow-env
python src/eda.py
python src/optimize_random_forest.py
python src/optimize_logistic_regression.py
python src/final_model.py
```

Les deux optimisations doivent s'exécuter sur le **même serveur MLflow**, car `final_model.py` compare leurs résultats. Les graines sont fixées (`random_state = 42`, graine Optuna 42) : les résultats sont reproductibles, avec de faibles écarts possibles selon les versions des bibliothèques.

`final_model.py` :
1. récupère le meilleur trial de chaque étude et retient celui au meilleur F1-score de validation ;
2. réentraîne le modèle sur train + validation ;
3. l'évalue sur le jeu de test, jamais utilisé pendant l'optimisation ;
4. l'enregistre dans le registre MLflow sous le nom `telco-churn-best-model`.

Le modèle est visible dans l'interface MLflow, menu Models.

## Prétraitement (commun aux deux modèles)

- `customerID` est supprimé ; 11 valeurs vides de `TotalCharges` (clients avec `tenure` = 0) sont remplacées par 0.
- `Churn` est encodée en 0 (reste) et 1 (part).
- Variables catégorielles : one-hot. Variables numériques : `StandardScaler`.
- Le prétraitement est ajusté sur l'entraînement seul (dans un `Pipeline`), sans fuite de données.
- Découpage stratifié : 60 % train (4 225), 20 % validation (1 409), 20 % test (1 409), `random_state = 42`.

## Organisation Git

Chaque étudiant travaille sur sa branche (`feat/optuna-random-forest`, `feat/optuna-logistic-regression`, `feat/final-model`), au moins 3 commits chacun, puis une Pull Request relue par l'autre étudiant avant fusion dans `main`.

## Résultats

À compléter après l'exécution de `final_model.py`.

| Métrique | Random Forest | Logistic Regression |
|---|---|---|
| F1-score (validation) | 0,6355 | À compléter |

## Choix du modèle final

À compléter : modèle retenu, métriques sur le jeu de test et justification.
