from src.data.loader import SOURCE_COLUMNS
import pandas as pd
from src.data.cleaning import clean_data
import json
from pathlib import Path


# Summarize the dataset size and fingerprint
def dataset_summary(df):
    return {
        "rows": len(df),
        "columns": len(SOURCE_COLUMNS),
        "dataset_sha256": df.attrs["dataset_sha256"],
        "scope": "raw"
    }
# Count missing values and calculate their fraction per column
def missing_values(df):
    counts = df[SOURCE_COLUMNS].isna().sum()

    return pd.DataFrame({
        "source_column": counts.index,
        "missing_count": counts.values,
        "missing_fraction": counts.values / len(df)
    })
# Summarize the data type and values of each column
def column_summary(df):
    rows = []

    for column in SOURCE_COLUMNS:
        values = df[column]
        numeric = pd.api.types.is_numeric_dtype(values)

        rows.append({
            "source_column": column,
            "dtype": str(values.dtype),
            "missing_count": values.isna().sum(),
            "unique_count": values.nunique(),
            "min": values.min() if numeric else None,
            "max": values.max() if numeric else None,
            "mean": values.mean() if numeric else None,
            "median": values.median() if numeric else None,
            "skew": values.skew() if numeric else None
        })

    return pd.DataFrame(rows)
# Count exact duplicate rows
def duplicate_count(df):
    return int(df.duplicated(subset=SOURCE_COLUMNS).sum())
# Count invalid values using the team's cleaning rules
def invalid_values(df, config):
    cleaned = clean_data(df, config)

    return cleaned.attrs["invalid_counts"]
# Save the EDA tables and quality results
def save_tables(raw, train, cleaned, output_dir):
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    with open(folder / "dataset_summary.json", "w") as file:
        json.dump(dataset_summary(raw), file, indent=4)

    column_summary(train).to_csv(
        folder / "column_summary.csv", index=False
    )

    missing_values(raw).to_csv(
        folder / "missing_values.csv", index=False
    )

    quality = {
        "duplicate_count": duplicate_count(raw),
        "invalid_counts": cleaned.attrs["invalid_counts"],
        "outlier_policy": "No statistical outlier removal or clipping.",
        "scope": "raw_and_deduplicated"
    }

    with open(folder / "data_quality.json", "w") as file:
        json.dump(quality, file, indent=4)