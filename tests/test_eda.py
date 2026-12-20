import pandas as pd

from src.data.loader import SOURCE_COLUMNS
from src.eda.analysis import missing_values, duplicate_count


# Create three simple example bookings
def example_data():
    df = pd.DataFrame({
        column: [None, None, None]
        for column in SOURCE_COLUMNS
    })

    df["Adults"] = [2, 2, None]
    return df
# Check that duplicate rows are counted correctly
def test_duplicates():
    df = example_data()
    assert duplicate_count(df) == 1
# Check that missing values are counted correctly
def test_missing_values():
    df = example_data()
    result = missing_values(df)

    adults = result[result["source_column"] == "Adults"]

    assert adults["missing_count"].iloc[0] == 1