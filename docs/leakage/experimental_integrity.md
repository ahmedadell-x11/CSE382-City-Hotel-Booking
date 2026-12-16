# Preliminary Experimental Integrity and Leakage Review

**Project:** CSE382 — City Hotel Booking Demand  
**Dataset:** H2 — City Hotel  
**Reviewer:** Mohammed Hassan Mohammed  
**Milestone:** Milestone 1  
**Review date:** December 16, 2026  
**Status:** Preliminary review completed; final experimental integrity verification pending.

## 1. Purpose

This document evaluates the preliminary data leakage safeguards, experimental boundaries, feature selection decisions and evaluation procedures implemented across the regression, classification, clustering and dimensionality reduction modules.

The objective is to ensure that reported model performance represents valid generalization rather than information leakage, inconsistent data partitions or inappropriate model selection.

## 2. Reviewed Evidence

The following task-specific leakage audits were reviewed:

- `docs/leakage/regression.csv`
- `docs/leakage/classification.csv`
- `docs/leakage/clustering.csv`

Their included predictors were compared against the approved feature definitions in `src/preprocessing/feature_schema.py`.

Review references:

- Regression and clustering: repository revision `5ce1d28059f51b3d73daa6fbe6c8ec791bfba73c`.
- Classification: PR #8, revision `af9fea38b23bba9154acac38b44b5591e18af465`.

The classification audit was reviewed from its proposed PR revision. Its review does not constitute approval of the entire classification implementation.

## 3. Feature Audit Summary

| Task | Reviewed columns | Included predictors | Excluded columns | Targets |
|---|---:|---:|---:|---:|
| Regression | 31 | 18 | 12 | 1 |
| Classification | 31 | 18 | 12 | 1 |
| Clustering | 31 | 14 | 17 | 0 |
| Total | 93 | 50 | 41 | 2 |

All three audits contain 31 unique source columns. Their included predictors match the corresponding approved shared feature schema.

No unauthorized predictor was identified during this preliminary schema review.

## 4. Prediction-Time Assumptions

The supervised tasks assume that predictions are generated using information available when a hotel reservation is initially created.

However, H2 contains retrospective booking records rather than verified snapshots of the initial reservation state.

Consequently, attributes such as planned arrival dates, stay duration, party composition, meal preferences and reserved room type are treated as booking-time proxies.

Their recorded values may reflect subsequent amendments.

The exclusion of explicitly outcome-related variables reduces leakage risk but does not prove that all remaining features were recorded before the prediction point.

This limitation must be acknowledged when interpreting model performance.

## 5. Regression Leakage Review

The regression task predicts Average Daily Rate (ADR).

ADR is used exclusively as the regression target and must never enter the predictor matrix.

IsCanceled is excluded because the eventual cancellation outcome is not available at the intended prediction point.

ReservationStatus and ReservationStatusDate are excluded because they contain information concerning later booking events.

AssignedRoomType, BookingChanges and DaysInWaitingList are excluded because their recorded values can reflect events occurring after reservation creation.

DepositType, CustomerType, RequiredCarParkingSpaces and TotalOfSpecialRequests are conservatively excluded because their initial availability cannot be established reliably.

Agent and Company identifiers are excluded to reduce memorization and uncertain availability risks.

The remaining 18 predictors match the approved regression schema.

**Preliminary assessment:** The regression feature audit is consistent with the agreed feature restrictions.

## 6. Classification Leakage Review

The classification task predicts the binary cancellation outcome, IsCanceled.

IsCanceled must be used only as the classification response and for the approved stratification procedure.

ReservationStatus is excluded because it can directly reveal the cancellation outcome.

ReservationStatusDate is excluded because it may disclose later reservation events.

ADR is excluded because the recorded rate may reflect subsequent adjustments and is not an approved cancellation predictor.

Other post-booking, uncertain-availability and identifier variables are excluded consistently with the shared feature policy.

The 18 included predictors match the approved classification schema.

**Preliminary assessment:** The classification feature decisions are consistent with the approved restrictions.

Classification PR #8 remains subject to its separate implementation review and integration requirements.

## 7. Clustering Leakage Review

The clustering task identifies booking behavior patterns without supervised target labels.

IsCanceled and ADR are excluded from clustering features to prevent known booking outcomes and recorded prices from defining the groups.

ReservationStatus and ReservationStatusDate are also excluded.

High-cardinality identifiers and selected geographical and calendar attributes are removed to emphasize the approved behavioral representation.

The resulting 14 predictors match the approved clustering schema.

All baseline and optimized clustering comparisons must use the same deterministic comparison sample and compatible preprocessing.

Clustering models fitted on all eligible bookings must not be introduced into supervised training or model selection, as their fitted transformations may incorporate observations from supervised validation or final-test partitions.

**Preliminary assessment:** The clustering feature audit is consistent with the approved unsupervised feature schema.

## 8. Canonical Dataset Partitions

The shared dataset preparation protocol specifies:

| Partition | Number of records |
|---|---:|
| Original H2 dataset | 79,330 |
| Duplicate records removed | 25,902 |
| Retained records | 53,428 |
| Training | 37,399 |
| Validation | 8,014 |
| Final test | 8,015 |

The supervised partition proportions are approximately 70%, 15% and 15%, respectively.

The project uses random seed 42 and five predefined training cross-validation folds.

All supervised experiments must reuse the canonical partition files and saved fold assignments.

Canonical split checksum:

`48c94477bf56ce246d372cf80f73ec4f911017e6b7eed12bd24c53d8a1539fcd`

Partition regeneration or unauthorized modification is prohibited during ordinary model development.

## 9. Preprocessing Fit Boundaries

All learned supervised preprocessing transformations must be fitted exclusively on the relevant training observations.

This requirement applies to:

- Numerical imputation.
- Categorical imputation.
- Numerical scaling.
- One-hot encoding.
- Rare-category grouping.
- Principal Component Analysis.
- Linear Discriminant Analysis.
- Model parameter estimation.

During cross-validation, each pipeline must be fitted independently within its training fold.

Validation observations must be transformed using the already fitted pipeline without refitting any transformation.

The final test partition must remain inaccessible during ordinary development.

## 10. Dimensionality Reduction Integrity

PCA and LDA are implemented as components of the shared supervised pipeline.

PCA uses scaled dense preprocessing and a fixed explained variance target of 95%.

LDA is restricted to binary classification with one discriminant component.

PCA transformations must be learned from training observations only. LDA transformations must be learned from training observations and their corresponding training labels only.

Controlled representation comparisons must maintain identical reference-model parameters, canonical partitions, fold assignments and preprocessing settings.

The original dense representation serves as the control for reduced-feature experiments.

Training PCA or LDA on the complete dataset before cross-validation is prohibited.

## 11. Evaluation and Model Selection Integrity

The primary supervised model selection criteria are:

- Regression: minimum validation MAE.
- Classification: maximum validation F1-score for the positive cancellation class.

Hyperparameter optimization uses the five canonical training folds.

Final supervised model selection uses independent validation results.

When validation scores are tied, selection proceeds according to cross-validation performance, baseline preference and lexicographic configuration identifiers.

Comparison records are validated for schema compliance, experiment identity, partition checksums, metric ranges and matching CV/validation configurations.

Final-test results are excluded from development comparisons and model selection.

The selection implementation prevents accidental overwriting of an existing selection record.

Reduced representations considered for deployment require comparable tuning evidence and the corresponding fitted transformation pipeline and metadata.

## 12. Outstanding Risks

| Risk | Required mitigation |
|---|---|
| Retrospective booking attributes | Document prediction-time assumptions and limitations |
| Historical guest information | Ensure historical counts exclude the current booking outcome |
| Inconsistent partition usage | Verify canonical row identities and checksums |
| Global preprocessing | Fit every transformation within the appropriate training boundary |
| Incomplete experiment records | Require matching CV and validation results |
| Repeated validation-driven changes | Follow the predefined experimental protocol |
| Premature final-test access | Keep the final-test lock enabled |
| Clustering-to-supervised leakage | Prevent unauthorized sharing of fitted full-data transformations |
| Reduced-model deployment | Verify tuning evidence, fitted reducers and artifact metadata |

## 13. Outstanding Integration Verification

The following checks remain necessary before final model selection and deployment:

1. Integrate the approved classification implementation.
2. Verify all required baseline and tuned experiment records.
3. Complete the dimensionality reduction comparisons.
4. Verify fitted pipeline artifacts and associated metadata.
5. Review all task-specific training and final-evaluation entry points.
6. Confirm that frozen selections cannot be altered by later