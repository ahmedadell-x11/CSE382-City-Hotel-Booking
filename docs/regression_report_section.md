# Regression: Average Daily Rate Prediction

## 1. Objective

The regression task predicts Average Daily Rate (ADR) for
City Hotel (H2) bookings using 18 supervised booking features.

Three regression algorithms were investigated:
Ridge Regression, Decision Tree Regressor, and Random Forest
Regressor. Baseline and tuned configurations were compared
using the same canonical development partitions.

The primary selection criterion was validation Mean Absolute
Error (MAE), where lower values indicate better performance.

## 2. Data and Experimental Methodology

The experiment uses the cleaned H2 dataset, canonical train,
validation, and held-out test partitions, and random seed 42.

The preprocessing pipeline handles numeric and categorical
features and is fitted within the supervised pipeline.

Five-fold cross-validation and validation-set results were
used during development. The final test remained locked
until the selected model was frozen and fitted.

The following metrics were recorded:

- MAE: average absolute prediction error.
- MSE: average squared prediction error.
- RMSE: square root of MSE; penalizes large errors.
- R2: proportion of target variance explained relative to
  a mean-prediction baseline.

## 3. Baseline and Tuned Model Comparison

Table 1. Validation performance using original features.

| Model | Configuration | MAE | RMSE | R2 |
|---|---|---:|---:|---:|
| Ridge | Baseline | 17.0351 | 24.2535 | 0.6634 |
| Ridge | Tuned | 17.0351 | 24.2535 | 0.6634 |
| Decision Tree | Baseline | 14.2690 | 64.6989 | -1.3953 |
| Decision Tree | Tuned | 13.6996 | 24.5318 | 0.6556 |
| Random Forest | Baseline | 11.3493 | 23.7632 | 0.6769 |
| Random Forest | Tuned | 11.3055 | 23.3701 | 0.6875 |

The tuned Random Forest achieved the lowest validation MAE,
11.3055, and was selected for final regression inference.

Tuning reduced Decision Tree validation MAE by 3.99%, compared
with 0.39% for Random Forest. Ridge showed no improvement.

The baseline Decision Tree displayed strong overfitting:
training MAE was 0.3536, while validation MAE was 14.2690.
Tuning reduced this gap substantially.

The selected tuned Random Forest had training MAE 4.3770,
cross-validation MAE 11.8310, and validation MAE 11.3055,
indicating a remaining training-to-development performance gap.

## 4. Accuracy and Computational Cost

Table 2. Random Forest development fitting comparison.

| Configuration | Validation MAE | Full fit time (s) |
|---|---:|---:|
| Baseline | 11.3493 | 261.62 |
| Tuned | 11.3055 | 515.71 |

The tuned configuration slightly improved accuracy but
required approximately 1.97 times the measured fitting time.
These are development fit durations, not inference latency.

Relevant figures:
- outputs/regression/comparison_validation_ranking.png
- outputs/regression/comparison_tuning_improvements.png
- outputs/regression/comparison_accuracy_runtime.png
- outputs/regression/comparison_generalization_gaps.png

## 5. Dimensionality Reduction: PCA

Table 3. Ridge validation comparison from the
dimensionality-reduction experiments.

| Configuration | Representation | MAE | RMSE | R2 |
|---|---|---:|---:|---:|
| Baseline | Original | 17.0342 | 24.2520 | 0.6634 |
| Baseline | PCA | 19.4408 | 28.1074 | 0.5479 |
| Tuned | PCA | 19.4407 | 28.1073 | 0.5479 |

For baseline Ridge, PCA increased validation MAE by
approximately 14.1%, indicating worse predictive performance
under this experiment's settings.

The supplied dimensionality-reduction validation records
establish the regression comparison for Ridge only.
They do not establish that PCA was evaluated on the selected
Random Forest.

PCA was therefore not used in the final regression pipeline,
which retained the original supervised feature representation.

Supporting figure:
- outputs/dimensionality_reduction/preliminary/regression/explained_variance.png

## 6. Model Selection and Final Fitting

The final selection was frozen before accessing test targets.

Selected model:
- Algorithm: Random Forest Regressor
- Configuration: Tuned
- Representation: Original features
- Number of estimators: 200
- Random seed: 42
- Parallel jobs: 1

The selected preprocessing and estimator were refitted
on the combined canonical training and validation partitions.

The fitted pipeline was saved locally as:

    artifacts/regression/final_pipeline.joblib

The selection and evidence manifest were preserved as
separate reproducibility records.

## 7. Official Held-Out Test Evaluation

The held-out test was evaluated exactly once, using 8,015
bookings and the already-fitted selected pipeline.

Table 4. Final held-out test results.

| Metric | Value |
|---|---:|
| MAE | 10.5619 |
| MSE | 334.6223 |
| RMSE | 18.2927 |
| R2 | 0.8142 |

The model explained approximately 81.42% of the variation
in ADR on the held-out test partition.

The MAE indicates an average absolute prediction error of
approximately 10.56 ADR units.

The test metrics were not used for selecting or tuning the
model. The final-test record is stored in:

    outputs/regression/final_test_evaluation.json

## 8. Prediction Interface and Demonstration

A validated inference adapter was implemented in:

    src/regression/inference.py

The JSON command-line interface is:

    scripts/predict_adr.py

Example command:

    python -m scripts.predict_adr --input examples/adr_booking_example.json

For the provided example booking, the validated interface
predicted ADR approximately 119.53.

This is an illustrative inference result, not an observed
actual ADR or an additional test accuracy measurement.

The inference adapter uses the shared 18-feature booking
validator and the already-fitted pipeline.

## 9. Diagnostics and Limitations

Saved development diagnostic figures include:
- outputs/regression/actual_vs_predicted.png
- outputs/regression/residuals.png
- outputs/regression/residual_distribution.png
- outputs/regression/cv_fold_metrics.png

These are saved development figures and must not be labeled
as final-test plots without separate supporting evidence.

The tuned Random Forest offers the strongest validation MAE
among the compared models, but it has higher fitting cost
and a relatively large serialized artifact.

The selected model also shows a training-to-validation error
gap. Performance may differ on bookings from different
periods, distributions, or unseen operational conditions.

The saved pipeline is approximately 580 MB and is not
included in Git. A separate model reconstruction or artifact
transfer process is needed for demonstrations on other
machines.

## 10. Reproducibility and Evidence

Primary saved sources:
- outputs/regression/validation_ranking.csv
- outputs/regression/baseline_tuned_comparison.csv
- outputs/regression/generalization_summary.csv
- outputs/regression/selection.json
- outputs/regression/evidence_manifest.json
- outputs/regression/final_test_evaluation.json
- outputs/dimensionality_reduction/results.csv

Additional instructions:
- docs/regression_reproducibility.md

Last verified full automated test suite:
752 passed, 5 skipped.

The regression-side inference interface is complete.
Integration into the shared team application must be
verified after the relevant development branches are merged.
