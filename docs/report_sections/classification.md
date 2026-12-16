# Classification: Hotel Booking Cancellation Prediction

## 1. Objective

The classification component aims to predict whether a City Hotel booking will be canceled using information available at the time of reservation.

The target variable is `IsCanceled`, which represents a binary classification problem:

- `0`: Booking was not canceled.
- `1`: Booking was canceled.

The model also estimates the probability that a booking will be canceled.

The prediction point is defined as booking creation. Because the H2 dataset contains retrospective booking records, the selected predictors are treated as proxies for information available at that time rather than verified historical snapshots.

## 2. Dataset and Feature Selection

The classification task uses the City Hotel H2 dataset, containing 79,330 original observations and 31 source attributes.

Following the shared preprocessing and cleaning procedure, 53,428 observations were retained after exact-duplicate removal.

The retained observations were divided into three predefined, stratified partitions:

| Partition | Observations |
|---|---:|
| Training | 37,399 |
| Validation | 8,014 |
| Test | 8,015 |

The classification model uses 18 approved input variables.

Eleven are numerical variables, including lead time, arrival-date components, planned stay duration, guest counts, and historical booking information.

Seven are categorical variables, including arrival month, meal plan, country, market segment, distribution channel, repeated-guest status, and reserved room type.

Features associated with later booking outcomes, reservation changes, final status, or uncertain availability at booking creation were excluded.

A complete audit of all 31 source columns is documented in `docs/leakage/classification.csv`.

## 3. Class Distribution

The training dataset contains 37,399 observations.

Approximately 30.04% represent canceled bookings, while approximately 69.96% represent non-canceled bookings.

This indicates a moderately imbalanced classification problem.

Because the non-canceled class is more common, accuracy alone is insufficient to assess the model. Precision, recall, F1-score, ROC-AUC, PR-AUC, and the confusion matrix are also reported.

The initial baseline does not use class weighting. The influence of class weighting will be investigated during Milestone 2.

## 4. Baseline Classification Model

Logistic Regression was selected as the initial classification baseline.

Although its name contains the word regression, Logistic Regression is a classification algorithm that estimates the probability of membership in a binary class.

The baseline was implemented using the shared scikit-learn preprocessing pipeline.

Its configuration was:

| Hyperparameter | Value |
|---|---|
| Model | Logistic Regression |
| `C` | 1.0 |
| `max_iter` | 1000 |
| `solver` | `lbfgs` |
| `random_state` | 42 |
| Decision threshold | 0.5 |

The baseline used default class weighting.

The decision threshold was fixed at 0.5, meaning that predicted cancellation probabilities greater than or equal to 0.5 were classified as canceled.

No hyperparameter optimization was performed during Milestone 1.

## 5. Preprocessing

The classification model uses the shared preprocessing implementation.

Numerical variables undergo median imputation and standard scaling.

Categorical variables undergo missing-value imputation followed by one-hot encoding, with support for previously unseen categories.

Preprocessing is included within the scikit-learn Pipeline so that statistics and transformations are learned only from the appropriate training observations.

The same fitted pipeline is subsequently applied to validation observations.

This prevents the validation dataset from influencing preprocessing parameters during model fitting.

## 6. Experimental Methodology

The baseline was evaluated using five-fold cross-validation and a separate validation dataset.

The five predefined training folds supplied by the shared data pipeline were reused.

For each cross-validation iteration, the model and preprocessing pipeline were fitted on four folds and evaluated on the remaining fold.

The cross-validation metrics reported below are the arithmetic means of the five individual fold scores. The confusion matrix is the sum of the five fold-level confusion matrices.

After cross-validation, the baseline was fitted on the full training partition and evaluated on the separate validation partition.

The final test partition remained locked throughout Milestone 1.

## 7. Experimental Results

### 7.1 Five-Fold Cross-Validation

| Metric | Mean CV Result |
|---|---:|
| Accuracy | 0.728709 |
| Precision | 0.598926 |
| Recall | 0.293217 |
| F1-score | 0.393661 |
| ROC-AUC | 0.746154 |
| PR-AUC | 0.554035 |

The summed cross-validation confusion matrix was:

| Actual / Predicted | Not Canceled | Canceled |
|---|---:|---:|
| Not Canceled | 23,959 | 2,206 |
| Canceled | 7,940 | 3,294 |

The model achieved a mean F1-score of approximately 0.394 across the five predefined folds.

### 7.2 Validation Results

| Metric | Validation Result |
|---|---:|
| Accuracy | 0.728475 |
| Precision | 0.601227 |
| Recall | 0.285002 |
| F1-score | 0.386697 |
| ROC-AUC | 0.743541 |
| PR-AUC | 0.548810 |

The validation confusion matrix was:

| Actual / Predicted | Not Canceled | Canceled |
|---|---:|---:|
| Not Canceled | 5,152 | 455 |
| Canceled | 1,721 | 686 |

The model correctly identified 686 cancellations but failed to identify 1,721 canceled bookings.

This produced a recall of approximately 28.50%.

### 7.3 Interpretation

The cross-validation and validation results were relatively consistent.

The mean cross-validation F1-score was 0.393661, compared with a validation F1-score of 0.386697.

The relatively small difference suggests that performance on the validation partition is consistent with the model's cross-validation behavior.

However, the model exhibits a substantial limitation in cancellation detection.

Although validation accuracy reached approximately 72.85%, the model identified only 28.50% of actual cancellations.

This demonstrates why accuracy must be interpreted alongside precision, recall, and F1-score.

ROC-AUC reached approximately 0.744, while PR-AUC, calculated using average precision, reached approximately 0.549.

These probability-based metrics provide additional information about model discrimination across classification thresholds.

## 8. Leakage Prevention

The classification pipeline follows the project's approved booking-creation prediction policy.

The response variable `IsCanceled` is excluded from the input features.

`ReservationStatus` and `ReservationStatusDate` are excluded because they contain information about the final booking outcome or subsequent reservation events.

Additional fields, including `BookingChanges`, `AssignedRoomType`, `DaysInWaitingList`, and `ADR`, are excluded because they may reflect information unavailable when the booking was initially created.

The model uses the shared canonical splits and applies preprocessing within the fitted pipeline.

The predefined cross-validation folds are used without creating alternative partitions.

Hyperparameter tuning and model selection do not access the final test set.

A detailed column-level audit is maintained separately for independent review.

## 9. Implementation and Reproducibility

The classification module currently includes:

- `config/classification.yaml`: Model configuration and search spaces.
- `src/classification/models.py`: Classification model constructors.
- `src/classification/train.py`: Training and runtime measurement.
- `src/classification/evaluate.py`: Cross-validation and validation evaluation.
- `tests/test_classification.py`: Classification-specific automated tests.
- `outputs/classification/results.csv`: Saved baseline experimental results.
- `docs/leakage/classification.csv`: Classification feature audit.

The baseline training and evaluation procedures were executed using Python 3.12 and the project's pinned dependencies.

The full automated test suite completed successfully with 210 passing tests.

The experiment logger stored two classification records: one for cross-validation and one for validation.

The validation training fit was measured at approximately 0.288 seconds in one recorded execution. Timing can vary across runs and systems.

## 10. Limitations and Planned Improvements

The initial Logistic Regression baseline provides a reproducible reference for subsequent model comparisons.

Its primary limitation is low recall for canceled bookings.

Possible contributing factors include class imbalance, the fixed decision threshold, the available booking-time predictors, and the linear decision boundary of Logistic Regression.

During Milestone 2, the classification component will:

1. Implement Decision Tree and Random Forest classifiers.
2. Compare all three baseline configurations.
3. Perform hyperparameter optimization using the shared search utility and predefined folds.
4. Evaluate the effect of class weighting.
5. Compare accuracy, precision, recall, F1, ROC-AUC, PR-AUC, and confusion matrices.
6. Generate ROC and precision-recall curves.
7. Support validation-based model selection and authorized final evaluation.
8. Export the selected fitted pipeline and metadata for application inference.

The selected model will be determined using validation F1-score, not final-test performance.

## 11. Milestone 1 Conclusion

The initial classification baseline was implemented and evaluated successfully.

Logistic Regression achieved a mean five-fold cross-validation F1-score of 0.393661 and a validation F1-score of 0.386697.

The results provide a reproducible reference for evaluating additional classification algorithms and class-weighting strategies.

The baseline demonstrates moderate discrimination between canceled and non-canceled bookings but limited sensitivity to actual cancellations.

Further experimentation is necessary before selecting a final classification model.