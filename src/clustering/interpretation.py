"""Interpret clustering results using original booking features."""

import pandas as pd

from src.utils.config import PROJECT_ROOT, load_config_for_tasks
from src.data.splits import get_task_data


def create_profiles(config: dict) -> pd.DataFrame:
    """Generate numerical and categorical cluster profiles."""

    settings = config["task_settings"]["clustering"]

    numeric_features = settings["numeric_features"]
    categorical_features = settings["categorical_features"]

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    )

    assignments = pd.read_csv(
        output_dir / "cluster_assignments.csv"
    )

    X, _ = get_task_data("clustering", "all", config)

    records = []

    group_columns = [
        "algorithm",
        "configuration",
        "sample_id",
        "label"
    ]

    for keys, group in assignments.groupby(group_columns):

        algorithm, configuration, sample_id, label = keys

        cluster_data = X.loc[group["row_id"].tolist()]

        size = len(cluster_data)

        base_record = {
            "algorithm": algorithm,
            "configuration": configuration,
            "sample_id": sample_id,
            "label": label,
            "size": size
        }

        # Numerical feature statistics
        for feature in numeric_features:

            values = cluster_data[feature]

            for statistic, value in [
                ("mean", values.mean()),
                ("median", values.median())
            ]:
                records.append({
                    **base_record,
                    "feature": feature,
                    "statistic": statistic,
                    "value": value
                })

        # Categorical feature distributions
        for feature in categorical_features:

            values = (
                cluster_data[feature]
                .astype("string")
                .fillna("__MISSING__")
            )

            distribution = values.value_counts(normalize=True)

            for category, proportion in distribution.items():

                records.append({
                    **base_record,
                    "feature": feature,
                    "statistic": f"proportion:{category}",
                    "value": proportion
                })

    profiles = pd.DataFrame(records)

    profiles.to_csv(
        output_dir / "cluster_profiles.csv",
        index=False,
        lineterminator="\n"
    )

    return profiles


if __name__ == "__main__":

    config = load_config_for_tasks(["clustering"])

    profiles = create_profiles(config)

    numerical = profiles[
        profiles["statistic"] == "mean"
    ]

    print("\nNumerical cluster profiles:\n")

    print(
        numerical.pivot(
            index="feature",
            columns="label",
            values="value"
        ).round(3).to_string()
    )

    categorical = profiles[
        profiles["statistic"].str.startswith("proportion:")
    ]

    dominant = (
        categorical
        .sort_values("value", ascending=False)
        .drop_duplicates(["label", "feature"])
        .sort_values(["label", "feature"])
    )

    print("\nDominant categorical characteristics:\n")

    print(
        dominant[
            ["label", "feature", "statistic", "value"]
        ].to_string(index=False)
    )

    print("\nCluster profiles saved successfully.")