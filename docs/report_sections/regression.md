
# Regression Component

**Author:** Ahmed Mokhtar Zahed  
**Development branch:** `mokhtar/regression`  
**Project:** CSE382 — City Hotel Booking Demand

## 1. Regression Objective

The objective of the regression component is to predict the
Average Daily Rate (ADR) associated with a hotel booking using
the City Hotel Booking Demand dataset (H2).

The problem is formulated as a supervised regression task,
where the input consists of approved booking-related features
and the target is the continuous numerical variable `ADR`.

For each booking, the regression model learns a mapping from
the input features to an estimated ADR value. The original
recorded ADR is used as the ground-truth target during model
training and evaluation.

The regression component uses only the H2 City Hotel dataset.
The H1 Resort Hotel dataset is excluded from all regression
experiments.

## 2. Prediction Point and Assumptions

The assumed prediction point is booking creation, when a
reservation is initially entered into the hotel booking system.

The regression model is restricted to features plausibly
available at this point. These include booking characteristics,
planned arrival information, guest counts, reserved room type,
market information, and previous booking history.

The approved regression schema contains 18 raw input features,
consisting of 11 numerical features and 7 categorical features.

The target variable `ADR`, the classification target
`IsCanceled`, the internal identifier `row_id`, and all other
fields excluded by the agreed feature policy are not used as
regression predictors.

The released dataset contains retrospective hotel booking
records rather than verified point-in-time booking snapshots.
Therefore, eligible features are treated as proxies for
information available at booking creation. Their values cannot
be guaranteed to represent the original state of every booking.

This assumption limits the interpretation of the experimental
results and will be considered when discussing the model's
potential real-world applicability.

The complete field-level justification and leakage analysis
will be documented in `docs/leakage/regression.csv`.

## 3. Planned Regression Methodology

The regression component will reuse the shared data loading,
cleaning, canonical splitting, feature schema, preprocessing,
and evaluation utilities implemented by the foundation owner.

The verified H2 dataset contains 79,330 original records and
31 source variables. Following the shared data preparation
process, 53,428 records remain.

The canonical data partitions contain:

| Partition | Number of records |
|---|---:|
| Training | 37,399 |
| Validation | 8,014 |
| Final test | 8,015 |

Five predefined cross-validation folds within the training
partition will be reused to ensure consistent and reproducible
model comparisons.

Statistical preprocessing will be fitted within each model
training pipeline and independently within each cross-validation
training fold.

Milestone 1 will establish an untuned Ridge Regression baseline.

Milestone 2 will extend the comparison to Ridge Regression,
Decision Tree Regression, and Random Forest Regression in
both baseline and hyperparameter-tuned configurations.

Mean Absolute Error (MAE) will be used as the optimization
and model-selection criterion. MAE, MSE, RMSE, and R² will
be reported for the required evaluation stages.

The final held-out test set will remain locked during model
development, feature selection, and hyperparameter optimization.
Final test evaluation will be performed only after the model
selection decision has been frozen under the agreed protocol.

## References

- CSE382 End-to-End Machine Learning Project Requirements,
  Section 7: Task A — Regression.
- CSE382 Team Project Handbook, corrected version 1.1,
  Sections 5.2 and 6.2.
- Hotel Booking Demand dataset publication:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
