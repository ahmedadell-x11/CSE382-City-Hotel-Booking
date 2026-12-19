# Final Experimental Integrity Audit

**Project:** CSE382 — City Hotel Booking Demand
**Reviewer:** Mohammed Hassan Mohammed
**Evidence reviewed:** integrated repository through `origin/develop` `aaf22f3` and saved PCA/LDA evidence
**Status:** Evidence and code review complete; local fitted-artifact verification remains open.

## Scope and evidence inventory

This audit inspected canonical split/configuration files, feature schemas, task pipelines, evaluation/finalization code, saved task results, search records, selections, final-test records and artifact metadata. The supervised split hash is `48c94477bf56ce246d372cf80f73ec4f911017e6b7eed12bd24c53d8a1539fcd`; the split contains 37,399 train, 8,014 validation and 8,015 test rows. The test partition is protected by the project configuration during development.

| Evidence | Result records | Searches / candidates |
|---|---:|---|
| Regression | 12: six CV and six validation | 3 searches; 12, 12 and 10 candidates |
| Classification | 12: six CV and six validation | 3 searches; 12, 10 and 12 candidates |
| Clustering | 6 common-sample, 1 full-data K-Means | 3 searches; 28, 28 and 42 candidates |
| Dimensionality reduction | 16: eight CV/validation pairs | 3 searches; 10 candidates each |

Evidence sources are `outputs/{regression,classification,clustering,dimensionality_reduction}/results.csv` and `search_results.json`, along with task selections and final-test records. The development-only consolidated comparison has 46 rows at `outputs/comparisons/development_primary_metrics.csv`; it omits final-test measurements.

## Leakage boundaries

The approved task feature schemas exclude target variables, outcome/status fields and the explicitly prohibited or uncertain post-booking/identifier predictors. Regression predicts ADR and excludes ADR from input features; classification uses `IsCanceled` only as its target and excludes status/outcome leakage fields. Clustering excludes supervised outcomes. The source data are retrospective bookings, so available fields cannot be proven to reflect their values at initial booking; report conclusions must retain this limitation.

Supervised pipelines perform imputation, encoding, scaling and PCA/LDA within the estimator pipeline, enabling transformations to be fitted inside each training fold. The saved evidence uses the canonical split identity and seed. The reduction evidence contains Ridge original-dense/PCA baselines and tuned PCA, plus Logistic Regression original/PCA/LDA baselines and tuned PCA/LDA. It has eight unique and complete CV/validation pairs and three searches. Audit checks found unique IDs, canonical hashes, configured grids, five fold scores for successful candidates, correct aggregate statistics, winner/tuned-parameter agreement and matching tuned CV metrics. Runtime values are finite measured records. No saved measured evidence was changed or recreated for this audit.

The search protocol uses shared search utilities and canonical folds. Regression optimizes CV MAE and classification optimizes CV positive-class F1. Validation is used only for the documented selection criteria. The final test is excluded from development comparisons and tuning. No final-test data were opened or used during this audit.

## Selection and clustering rationale

Regression selection is tuned original-feature Random Forest; classification selection is tuned original-feature Random Forest at threshold 0.5. Their saved final-test result records agree with the frozen model identities and parameters. Final-test metrics are reported descriptively and do not change either selection.

The clustering searches and outputs preserve the common 5,000-row comparison sample and adjusted dense preprocessing. The highest raw accepted Agglomerative search silhouette is Complete/Manhattan, two clusters, 0.314362. The approved selection is Ward/Euclidean, two clusters, 0.257207, due to the saved stability and cluster-size eligibility evidence: Ward passed all five independent samples and subsamples, whereas Complete/Manhattan did not. The search winner was not rewritten to match the policy selection. Full-data K-Means is a distinct result with five clusters over all eligible rows and must not be mixed with common-sample comparisons.

## Final-test state and artifact handoff

The saved regression final-test record reports 8,015 rows, canonical split hash and `test_evaluated: true`. The frozen `outputs/regression/selection.json` intentionally retains `test_evaluated: false` as pre-evaluation selection evidence. These flags describe different workflow stages. Mokhtar confirmed this contract; the selection file must remain unchanged.

The classification selection, final-test record and updated artifact metadata now all say `test_evaluated: true`. Hala's integrated application verifies the selected artifact checksum before prediction. Regression metadata has no equivalent status field.

Both artifact metadata files include selected model identity, feature schema and canonical split hash; classification also records classes and threshold 0.5. The fitted `.joblib` files are absent from this checkout, so this audit cannot independently compare their checksums or smoke-test inference. Mokhtar reports that the handbook-required `artifacts/regression/best_pipeline.joblib` has been exported locally and its SHA-256 matches committed regression metadata. The regression artifact remains intentionally outside Git. The model owners and Hala must make the matching local fitted files available for the live demonstration.

## Audit result

**PASS:** saved evidence identity/pair/search checks; controlled PCA/LDA protocol; selection/test separation; documented clustering stability rationale.
**WARNING:** fitted pipelines are unavailable in this checkout for independent inference validation.
**LIMITATION:** retrospective source records cannot establish the exact feature values available at booking creation.

Supporting comparison and task-specific reports: `docs/report_sections/evaluation_dimensionality_reduction.md`, `docs/report_sections/experimental_protocol.md`, and `docs/report_sections/clustering.md`.
