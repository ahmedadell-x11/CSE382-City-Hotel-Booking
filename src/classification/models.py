"""Classification model constructors for City Hotel bookings."""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


MODEL_CLASSES = {
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
}


def get_model(model_name: str, config: dict):
    """Return an unfitted classifier using configured baseline parameters."""

    if model_name not in MODEL_CLASSES:
        raise ValueError(
            f"Unsupported classification model: {model_name}"
        )

    settings = config["task_settings"]["classification"]
    parameters = settings["models"][model_name].copy()

    return MODEL_CLASSES[model_name](**parameters)