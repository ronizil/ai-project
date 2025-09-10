# classification.py

from typing import Dict, Any
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
import xgboost as xgb

def train_classifiers(X_train, y_train, X_val=None, y_val=None) -> Dict[str, Any]:
    """
    Train selected classifiers for diamond cut prediction.
    If validation data is provided, it will be used for models that support it.
    Returns a dictionary of trained models.
    """

    classifiers = {
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": xgb.XGBClassifier(
            eval_metric="mlogloss",
            random_state=42,
            n_estimators=500
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=500,
            random_state=42,
            early_stopping=True if X_val is not None else False,
            validation_fraction=0.2 if X_val is None else 0.1
        )
    }

    trained_models = {}
    for name, clf in classifiers.items():
        print(f"Training {name}...")

        if name == "XGBoost" and X_val is not None and y_val is not None:
            # Set early stopping explicitly for XGBoost
            clf.set_params(early_stopping_rounds=20)
            clf.fit(X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False)
        else:
            clf.fit(X_train, y_train)

        trained_models[name] = clf

    return trained_models
