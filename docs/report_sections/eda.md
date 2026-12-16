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
The original dataset contained 79,330 rows. After removing 25,902 exact duplicate rows, 53,428 rows remained for modeling.
No invalid values were found in the numerical count fields
checked by the cleaning rules.

## Distributions and Outliers
The training data showed that LeadTime and ADR are right-skewed.
Some bookings have unusually high values compared with the majority.
No statistical outliers were automatically removed or clipped.
In the training data, LeadTime ranged from 0 to 629 days,with a median of 50 days. Its positive skew indicates that some bookings were made much further in advance.
The Adults column ranged from 0 to 4 and contained
5 unique values.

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