"""Interpret clustering results using original booking features."""

import pandas as pd

from src.utils.config import PROJECT_ROOT, load_config_for_tasks
from src.data.splits import get_task_data


def _build_profiles(assignments, X, settings):
    """Calculate profiles for each clustering configuration."""

    numeric_features = settings["numeric_features"]
    categorical_features = settings["categorical_features"]

    records = []

    group_columns = [
        "algorithm",
        "configuration",
        "sample_id",
        "label"
    ]

    if assignments.duplicated(
        subset=[
            "algorithm",
            "configuration",
            "sample_id",
            "row_id"
        ]
    ).any():
        raise ValueError("Duplicate cluster assignments.")

    if not assignments["row_id"].isin(X.index).all():
        raise ValueError("Unknown booking row IDs.")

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

        # Numerical feature statistics.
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

        # Categorical feature distributions.
        for feature in categorical_features:

            values = (
                cluster_data[feature]
                .astype("string")
                .fillna("__MISSING__")
            )

            distribution = values.value_counts(
                normalize=True
            )

            for category, proportion in distribution.items():

                records.append({
                    **base_record,
                    "feature": feature,
                    "statistic": f"proportion:{category}",
                    "value": proportion
                })

    return pd.DataFrame(records)


def create_profiles(config: dict) -> pd.DataFrame:
    """Generate and save official and supplementary profiles."""

    settings = config["task_settings"]["clustering"]

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    )

    X, _ = get_task_data(
        "clustering",
        "all",
        config
    )

    assignments = pd.read_csv(
        output_dir / "cluster_assignments.csv"
    )

    profiles = _build_profiles(
        assignments,
        X,
        settings
    )

    profiles.to_csv(
        output_dir / "cluster_profiles.csv",
        index=False,
        lineterminator="\n"
    )

    supplementary_path = (
        output_dir / "hierarchical_cosine_assignments.csv"
    )

    if supplementary_path.exists():

        supplementary_assignments = pd.read_csv(
            supplementary_path
        )

        supplementary_profiles = _build_profiles(
            supplementary_assignments,
            X,
            settings
        )

        supplementary_profiles.to_csv(
            output_dir / "hierarchical_cosine_profiles.csv",
            index=False,
            lineterminator="\n"
        )

    print("Official cluster profiles saved successfully.")

    return profiles


def display_profiles(profiles: pd.DataFrame) -> None:
    """Display cluster characteristics for each experiment."""

    groups = profiles.groupby([
        "algorithm",
        "configuration",
        "sample_id"
    ])

    for keys, group in groups:

        algorithm, configuration, sample_id = keys

        print("\n" + "=" * 70)
        print("Algorithm:", algorithm)
        print("Configuration:", configuration)
        print("Sample:", sample_id)
        print("=" * 70)

        sizes = (
            group[["label", "size"]]
            .drop_duplicates()
            .sort_values("label")
        )

        sizes["percentage"] = (
            sizes["size"] / sizes["size"].sum() * 100
        )

        print("\nCluster sizes:\n")

        print(
            sizes.round(2).to_string(index=False)
        )

        numerical = group[
            group["statistic"] == "mean"
        ]

        print("\nNumerical cluster profiles:\n")

        print(
            numerical.pivot(
                index="feature",
                columns="label",
                values="value"
            ).round(3).to_string()
        )

        categorical = group[
            group["statistic"].str.startswith("proportion:")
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
            ].round(4).to_string(index=False)
        )


if __name__ == "__main__":

    config = load_config_for_tasks(["clustering"])

    profiles = create_profiles(config)

    # Display optimized official configurations.
    display_profiles(
        profiles[profiles["configuration"] == "tuned"]
    )

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "clustering"
    )

    supplementary_path = (
        output_dir / "hierarchical_cosine_profiles.csv"
    )

    if supplementary_path.exists():

        print("\nPROVISIONAL HIERARCHICAL CONFIGURATION")

        supplementary = pd.read_csv(
            supplementary_path
        )

        display_profiles(supplementary)

    print("\nAll cluster profiles generated successfully.")