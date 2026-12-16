# Exploratory Data Analysis

## Dataset Overview
The original dataset contains 79,330 bookings and 31 columns.
It includes numerical and categorical information about hotel bookings.

## Missing Values
The main missing values were found in:
- Company: 75,641 (95.35%)
- Agent: 8,131 (10.25%)
- Country: 24
- Children: 4

Company and Agent have substantial missing data, which should be
considered during feature selection and preprocessing.

## Data Quality
The original dataset contains 25,902 exact duplicate rows.
The configured validation checks found no invalid values in the
numerical fields checked.

## Distributions and Outliers
The training data showed that LeadTime and ADR are right-skewed.
Some bookings have unusually high values compared with the majority.
No statistical outliers were automatically removed or clipped.

![Training Data Distributions](../../outputs/eda/distributions.png)

![Training Data Outliers](../../outputs/eda/outliers.png)

## Correlation Analysis
A correlation heatmap was generated using numerical training features
to examine relationships between variables.

![Training Data Correlations](../../outputs/eda/correlations.png)

## Conclusion
The analysis identified missing values, duplicate rows, and skewed
numerical features. These findings help guide preprocessing and
feature selection. Training distributions were used to avoid
leakage from the held-out test set.