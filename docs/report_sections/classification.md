# Classification: Hotel Booking Cancellation Prediction

## 1. Objective

The classification component aims to predict whether a City Hotel booking will be canceled using information available at the time of reservation.

The target variable is `IsCanceled`, representing a binary classification problem:

- `0`: Booking was not canceled.
- `1`: Booking was canceled.

The model also estimates the probability that a booking will be canceled.

The prediction point is defined as booking creation. Since the H2 dataset contains retrospective booking records, the selected predictors are treated as proxies for information available at that time rather than verified historical snapshots.

## 2. Dataset and Feature Selection

The classification task uses the City Hotel H2 dataset, containing 79,330 original observations and 31 source attributes.

Following the shared preprocessing and cleaning procedure, 53,428 observations were retained after exact-duplicate removal.

The retained observations were divided into three predefined, stratified partitions:

| Partition | Observations |
|---|---:|
| Training | 37,399 |
| Validation | 8,014 |
| Test | 8,015 |

The classification model uses 18 approved input variables:

- 11 numerical variables.
- 7 categorical variables.

Numerical variables include lead time, arrival-date components, planned stay duration, guest counts, and historical booking information.

Categorical variables include arrival month, meal plan, country, market segment, distribution channel, repeated-guest status, and reserved room type.

Features associated with later booking outcomes, reservation changes, final status, or uncertain availability at booking creation were excluded.

A complete audit of all 31 source columns is maintained in:

`docs/leakage/classification.csv`

## 3. Class Distribution

The training dataset contains 37,399 observations.

Approximately 30.04% represent canceled bookings, while 69.96% represent non-canceled bookings.

This indicates a moderately imbalanced classification problem.

Consequently, accuracy alone is insufficient to assess performance. Precision, recall, F1-score, ROC-AUC, PR-AUC, and confusion matrices are also reported.

Class weighting was investigated during Milestone 2 to evaluate its influence on cancellation detection.

## 4. Preprocessing

The classification models use the shared preprocessing implementation.

Numerical variables undergo:

1. Median imputation.
2. Standard scaling.

Categorical variables undergo:

1. Missing-value imputation.
2. One-hot encoding with support for previously unseen categories.

Preprocessing is included within the scikit-learn Pipeline.

This ensures that preprocessing statistics are learned exclusively from the relevant training observations.

During cross-validation, a fresh pipeline is fitted independently for every fold, preventing information from validation folds from influencing preprocessing.

The same fitted pipeline is subsequently applied to the separate validation partition.

## 5. Baseline Classification Models — Milestone 1

Three supervised classification algorithms were implemented and evaluated.

### 5.1 Logistic Regression

Logistic Regression was selected as the initial reference classifier.

Its baseline configuration was:

| Hyperparameter | Value |
|---|---|
| Model | Logistic Regression |
| `C` | 1.0 |
| `max_iter` | 1000 |
| `solver` | `lbfgs` |
| `random_state` | 42 |
| `class_weight` | Default |
| Decision threshold | 0.5 |

Logistic Regression estimates the probability of membership in the cancellation class and applies a fixed decision threshold of 0.5.

### 5.2 Decision Tree

Decision Tree was implemented as a nonlinear classification alternative.

It provides interpretable decision rules and can model nonlinear relationships between booking characteristics and cancellation outcomes.

The approved project configuration and fixed random seed were used for baseline evaluation.

### 5.3 Random Forest

Random Forest was implemented as an ensemble classification algorithm.

It combines predictions from multiple decision trees to improve predictive performance and capture more complex relationships.

The baseline configuration uses 100 estimators and the approved project random seed.

### 5.4 Baseline Comparison

All three classifiers were evaluated using the same preprocessing methodology, canonical dataset partitions, and five-fold cross-validation protocol.

The results were:

| Model | Mean CV F1 | Validation F1 |
|---|---:|---:|
| Logistic Regression | 0.393661 | 0.386697 |
| Decision Tree | 0.513411 | 0.522010 |
| Random Forest | 0.529905 | 0.527106 |

Random Forest achieved the highest baseline F1-score, followed by Decision Tree and Logistic Regression.

These experiments established the reference performance for Milestone 2.

## 6. Experimental Methodology

The classification models were evaluated using five-fold cross-validation and a separate validation dataset.

The five predefined training folds supplied by the shared data pipeline were reused.

For each cross-validation iteration:

1. A fresh copy of the model pipeline is created.
2. Preprocessing is fitted using four training folds.
3. The classifier is trained on the transformed observations.
4. Predictions and positive-class probabilities are generated for the remaining fold.
5. Classification metrics are calculated.

The reported cross-validation metrics represent the arithmetic means of the five individual fold scores. Confusion matrices are aggregated across folds.

After cross-validation, each model is fitted on the complete training partition and evaluated on the separate validation partition.

The final test partition remains locked throughout development and model selection.

## 7. Baseline Validation Results

The following table summarizes the validation performance of the three baseline classifiers.

| Model | F1 | Recall | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.3867 | 0.2850 | 0.7435 | 0.5488 |
| Decision Tree | 0.5220 | 0.5222 | 0.6607 | 0.4203 |
| Random Forest | 0.5271 | 0.4524 | 0.8029 | 0.6399 |

### 7.1 Initial Logistic Regression Results

The initial Logistic Regression validation results were:

| Metric | Result |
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

This demonstrated the limitation of the initial baseline in detecting the minority class.

## 8. Hyperparameter Optimization — Milestone 2

Following baseline evaluation, hyperparameter optimization was implemented to improve classification performance.

The shared tuning utilities and canonical five-fold cross-validation splits were used.

The final test partition was not accessed during hyperparameter selection.

### 8.1 Logistic Regression Tuning

Grid Search was used to investigate 10 parameter candidates.

The search explored the regularization parameter `C` and class-weighting strategy.

Best configuration:

| Parameter | Value |
|---|---|
| `C` | 100.0 |
| `class_weight` | `balanced` |
| `max_iter` | 1000 |
| `solver` | `lbfgs` |
| `random_state` | 42 |

Results:

| Metric | Result |
|---|---:|
| Best CV F1 | 0.556005 |
| Validation F1 | 0.548234 |

Class weighting substantially improved cancellation detection compared with the original Logistic Regression baseline.

### 8.2 Decision Tree Tuning

Randomized Search was used to investigate 12 parameter candidates.

The search explored:

- Maximum tree depth.
- Minimum samples per leaf.
- Splitting criterion.
- Class weighting.

Best configuration:

| Parameter | Value |
|---|---|
| `min_samples_leaf` | 1 |
| `max_depth` | 5 |
| `criterion` | `gini` |
| `class_weight` | `balanced` |

Results:

| Metric | Result |
|---|---:|
| Best CV F1 | 0.583305 |
| Validation F1 | 0.582180 |

The tuned Decision Tree achieved substantially better F1 performance than its baseline configuration.

### 8.3 Random Forest Tuning

Randomized Search was used to investigate Random Forest hyperparameter configurations.

The search considered the number of estimators, maximum feature selection strategy, maximum tree depth, and class weighting.

Best configuration:

| Parameter | Value |
|---|---|
| `n_estimators` | 100 |
| `max_features` | `sqrt` |
| `max_depth` | 20 |
| `class_weight` | `balanced` |

Results:

| Metric | Result |
|---|---:|
| Best CV F1 | 0.601802 |
| Validation F1 | 0.605053 |

Random Forest achieved the highest validation F1-score among the three tuned classifiers.

## 9. Tuned Model Comparison

All three tuned classifiers were evaluated on the same validation partition.

The comparison was generated using:

`scripts/run_classification_comparison.py`

### 9.1 Validation Performance

| Model | F1 | Recall | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 0.6051 | 0.7860 | 0.8032 | 0.6463 |
| Decision Tree | 0.5822 | 0.8999 | 0.7425 | 0.4934 |
| Logistic Regression | 0.5482 | 0.6705 | 0.7439 | 0.5439 |

Random Forest achieved the highest F1-score, ROC-AUC, and PR-AUC.

Decision Tree achieved the highest recall, identifying a larger proportion of actual cancellations, although its overall F1-score was lower.

This demonstrates the trade-off between identifying as many cancellations as possible and maintaining a balanced relationship between precision and recall.

### 9.2 Best Validation Configuration

The best-performing configuration by validation F1-score was the tuned Random Forest.

Its validation results included:

| Metric | Result |
|---|---:|
| Accuracy | 0.6681 |
| Precision | 0.4918 |
| Recall | 0.7860 |
| F1-score | 0.6051 |
| ROC-AUC | 0.8032 |
| PR-AUC | 0.6463 |

The confusion matrix was:

| Actual / Predicted | Not Canceled | Canceled |
|---|---:|---:|
| Not Canceled | 3,652 | 1,955 |
| Canceled | 515 | 1,892 |

The tuned Random Forest identified 1,892 cancellations compared with 686 identified by the original Logistic Regression baseline.

This represents a substantial improvement in cancellation detection.

The Random Forest is therefore the strongest current candidate based on the validation F1-score. Final model selection and any authorized final evaluation must follow the project's approved protocol.

## 10. Experimental Reproducibility and Integrity

The classification implementation uses the shared project architecture and standardized experiment logger.

### 10.1 Baseline Reproduction

A dedicated script was implemented:

`scripts/run_classification_baselines.py`

It reproduces all three baseline classifiers and generates six standardized experiment records:

- Logistic Regression CV.
- Logistic Regression validation.
- Decision Tree CV.
- Decision Tree validation.
- Random Forest CV.
- Random Forest validation.

Execution:

```powershell
python -m scripts.run_classification_baselines
```

The runner preserves existing experiments, rejects duplicate identifiers, detects conflicting evidence, creates backups before writing, and avoids unnecessary result-file rewrites.

Baseline execution is also protected by a frozen-selection guard. If `outputs/classification/selection.json` exists, execution stops with a `PermissionError` before training or writing experimental results.

### 10.2 Hyperparameter Tuning

The tuning procedure is implemented through:

`scripts/run_classification_tuning.py`

Examples:

```powershell
python -m scripts.run_classification_tuning --model logistic_regression
```

```powershell
python -m scripts.run_classification_tuning --model decision_tree
```

```powershell
python -m scripts.run_classification_tuning --model random_forest
```

The search results and experiment records are preserved under:

`outputs/classification/`

The comparison can be reproduced using:

```powershell
python -m scripts.run_classification_comparison
```

### 10.3 Experiment Logging

The shared experiment logger records:

- Experiment identifier.
- Model name.
- Configuration.
- Feature representation.
- Preprocessing description.
- Model parameters.
- Evaluation split.
- Classification metrics.
- Training time.
- Dataset split hash.
- Random seed.

The experiment identifier distinguishes the model, configuration, representation, evaluation split, and experiment type.

The current classification results contain 12 experiment records covering baseline and tuned cross-validation and validation evaluations.

Three hyperparameter search records are also preserved.

### 10.4 Experimental Protection

The implementation maintains the following safeguards:

1. Canonical dataset partitions remain unchanged.
2. The final test partition remains locked.
3. Cross-validation uses predefined folds.
4. Preprocessing is fitted within the appropriate training folds.
5. Existing experiment records are preserved.
6. Duplicate experiment identifiers are rejected.
7. Conflicting experimental evidence is rejected.
8. Model and representation identifiers are checked against the actual fitted pipeline.
9. Hyperparameter selection uses development-stage evidence only.
10. Baseline execution is blocked when `selection.json` exists, preventing modifications to experimental evidence after model selection has been frozen.

## 11. Automated Verification

Classification-specific automated tests cover:

- Model construction.
- Feature selection.
- Training pipeline integrity.
- Training-time recording.
- Cross-validation evaluation.
- Validation evaluation.
- Decision threshold validation.
- Model and representation identity.
- Experiment record integrity.
- Baseline reproduction.
- Duplicate and conflicting experiment detection.
- Final test protection.

Dedicated baseline runner tests are maintained in:

`tests/test_classification_baselines.py`

The baseline runner test suite contains nine automated tests covering experimental reproducibility, evidence preservation, conflict detection, and frozen-selection protection.

The complete project test suite was executed successfully:

**296 tests passed and 5 tests skipped.**

The verification includes both classification-specific tests and the shared project tests.

## 12. Limitations and Future Work

Although the tuned Random Forest achieved the highest validation F1-score, several limitations remain.

First, its precision is approximately 49.18%, meaning that a substantial number of predicted cancellations are false positives.

Second, Decision Tree achieved higher recall than Random Forest, indicating that the best model may depend on the operational cost of missed cancellations versus false alerts.

Third, the H2 dataset is retrospective, and the booking-creation prediction policy relies on the availability assumptions documented in the feature audit.

Further work should consider:

1. Completing dimensionality-reduction comparisons where applicable.
2. Examining precision-recall trade-offs and alternative decision thresholds using validation data.
3. Evaluating model stability.
4. Completing model serialization and inference integration.
5. Performing final evaluation only when authorized by the shared project protocol.

## 13. Conclusion

The classification component progressed from an initial Logistic Regression baseline to a comparative evaluation of three supervised learning algorithms with hyperparameter optimization.

The initial Logistic Regression baseline achieved a validation F1-score of 0.386697.

After tuning, the validation F1-scores improved to:

- Logistic Regression: 0.548234.
- Decision Tree: 0.582180.
- Random Forest: 0.605053.

The tuned Random Forest achieved the strongest overall F1-score and probability-based discrimination among the evaluated models, while Decision Tree achieved the highest cancellation recall.

The implementation follows the shared preprocessing and evaluation architecture, preserves canonical dataset partitions, maintains experimental records, and protects the final test set.

The classification experiments establish a reproducible foundation for further dimensionality-reduction analysis, final model validation, and application integration.