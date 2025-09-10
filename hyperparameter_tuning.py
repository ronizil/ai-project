# hyperparameter_tuning.py

from typing import Dict, Any
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import xgboost as xgb


def tune_hyperparameters(X_train, y_train) -> Dict[str, Any]:
    """
    Perform hyperparameter tuning for selected models using GridSearchCV.
    Returns best estimators for each model.
    """

    best_models = {}

    # === Decision Tree ===
    dt_params = {
        "max_depth": [3, 5, 10, None],
        "min_samples_split": [2, 5, 10]
    }
    dt_grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid=dt_params,
        cv=3,
        scoring="accuracy",
        n_jobs=-1
    )
    dt_grid.fit(X_train, y_train)
    best_models["DecisionTree"] = dt_grid.best_estimator_

    # === Random Forest ===
    rf_params = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5]
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid=rf_params,
        cv=3,
        scoring="accuracy",
        n_jobs=-1
    )
    rf_grid.fit(X_train, y_train)
    best_models["RandomForest"] = rf_grid.best_estimator_

    # === MLP ===
    mlp_params = {
        "hidden_layer_sizes": [(64,), (128,), (64, 32)],
        "activation": ["relu", "tanh"],
        "alpha": [0.0001, 0.001],  # L2 regularization
        "learning_rate_init": [0.001, 0.01]
    }
    mlp_grid = GridSearchCV(
        MLPClassifier(max_iter=500, random_state=42, early_stopping=True),
        param_grid=mlp_params,
        cv=3,
        scoring="accuracy",
        n_jobs=-1
    )
    mlp_grid.fit(X_train, y_train)
    best_models["MLP"] = mlp_grid.best_estimator_

    # === XGBoost ===
    xgb_params = {
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.1, 0.2],
        "n_estimators": [200, 500],
        "subsample": [0.8, 1.0]
    }
    xgb_grid = GridSearchCV(
        xgb.XGBClassifier(eval_metric="mlogloss", random_state=42, use_label_encoder=False),
        param_grid=xgb_params,
        cv=3,
        scoring="accuracy",
        n_jobs=-1
    )
    xgb_grid.fit(X_train, y_train)
    best_models["XGBoost"] = xgb_grid.best_estimator_

    return best_models
