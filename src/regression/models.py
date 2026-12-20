
"""Configuration-driven regression model constructors."""

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor


def get_model(
    model_name: str,
    config: dict,
) -> BaseEstimator:
    """Return a new unfitted regression estimator.

    Parameters
    ----------
    model_name : str
        Identifier of the requested regression model.
    config : dict
        Loaded project configuration containing regression settings.

    Returns
    -------
    BaseEstimator
        A new unfitted scikit-learn regression estimator.

    Raises
    ------
    ValueError
        If the model is unsupported or not yet implemented,
        or its configuration is missing.
    """

    # Implemented regression model constructors.
    constructors = {
        "ridge": Ridge,
        "decision_tree": DecisionTreeRegressor,
        "random_forest": RandomForestRegressor,
    }

    if model_name not in constructors:
        raise ValueError(
            f"Unsupported regression model: {model_name!r}. "
            f"Implemented models: {sorted(constructors)}."
        )

    # Retrieve task-specific model parameters.
    try:
        parameters = config["task_settings"]["regression"]["models"][
            model_name
        ]
    except KeyError as exc:
        raise ValueError(
            f"Missing regression configuration for {model_name!r}."
        ) from exc

    # Return a new estimator without fitting it.
    return constructors[model_name](**parameters)
