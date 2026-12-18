# Consolidated Evaluation and Dimensionality Reduction

**Owner:** Mohammed Hassan Mohammed
**Evidence status:** Final saved development and authorized final-test records reviewed
**Canonical supervised split hash:** `48c94477bf56ce246d372cf80f73ec4f911017e6b7eed12bd24c53d8a1539fcd`

## Evidence and scope

This report uses the tracked task evidence in `outputs/{regression,classification,clustering,dimensionality_reduction}/` and selection/final-evaluation JSON files. The consolidated development comparison is `outputs/comparisons/development_primary_metrics.csv` with its figure `outputs/comparisons/development_primary_metrics.png`; it contains 46 validated development rows and deliberately excludes final-test results. It is not used to revise frozen selections.

Regression and classification each have 12 CV/validation result records (three baseline and three tuned candidates, each with a pair) and three search records. Dimensionality reduction has 16 records (eight CV/validation pairs) and three searches. All use the canonical supervised split identity and seed 42. The supervised partition sizes are 37,399 train, 8,014 validation and 8,015 test; final-test records refer to the held-out 8,015 rows.

## Regression: original features and PCA

| Model / representation | Configuration | CV MAE | Validation MAE |
|---|---|---:|---:|
| Decision Tree / original | Baseline | 14.674561 | 14.269000 |
| Decision Tree / original | Tuned | 14.403358 | 13.699582 |
| Random Forest / original | Baseline | 11.851042 | 11.349313 |
| Random Forest / original | Tuned | 11.831043 | 11.305547 |
| Ridge / original sparse | Baseline | 17.330560 | 17.035137 |
| Ridge / original sparse | Tuned | 17.330560 | 17.035137 |
| Ridge / original dense control | Baseline | 17.330652 | 17.034244 |
| Ridge / PCA | Baseline | 19.705971 | 19.440775 |
| Ridge / PCA | Tuned | 19.705882 | 19.440671 |

The two Ridge PCA comparisons use the same ten-combination alpha/intercept grid, MAE objective and canonical folds; both search records are present. PCA increased Ridge validation MAE relative to the dense original control. The frozen regression choice is tuned original-feature Random Forest. Its saved final-test result is MAE 10.561915, RMSE 18.292684 and R² 0.814195.

## Classification: original features, PCA and LDA

| Model / representation | Configuration | CV F1 | Validation F1 |
|---|---|---:|---:|
| Decision Tree / original | Baseline | 0.513411 | 0.522010 |
| Decision Tree / original | Tuned | 0.583305 | 0.582180 |
| Random Forest / original | Baseline | 0.529905 | 0.527106 |
| Random Forest / original | Tuned | 0.601802 | 0.605053 |
| Logistic Regression / original | Baseline | 0.393661 | 0.386697 |
| Logistic Regression / original | Tuned | 0.556005 | 0.548234 |
| Logistic Regression / PCA | Baseline | 0.338459 | 0.335530 |
| Logistic Regression / PCA | Tuned | 0.542405 | 0.536745 |
| Logistic Regression / LDA | Baseline | 0.394728 | 0.398778 |
| Logistic Regression / LDA | Tuned | 0.551778 | 0.550052 |

The frozen classification choice is tuned original-feature Random Forest at threshold 0.5. Its separate final-test record reports F1 0.603332, accuracy 0.691079, ROC AUC 0.802514 and PR AUC 0.641186. Test performance is descriptive and was not used to select the model. PCA and LDA are controlled representation experiments; the saved tuned reduced candidates do not replace the original-feature selection.

## Clustering

The official evidence has six common-sample records, one full-data K-Means record and three searches (98 total candidates: K-Means 28, GMM 28, Agglomerative 42). Common-sample records use the same 5,000-row sample and adjusted dense preprocessing. The selected K-Means uses five clusters; its full-data record covers all eligible bookings and reports silhouette 0.141363 with cluster counts 464, 1,116, 859, 1,904 and 657.

Agglomerative's highest raw accepted search silhouette is Complete/Manhattan with two clusters (0.314362), but its stability and cluster-size checks fail the agreed eligibility rationale. The saved model selection is Ward/Euclidean with two clusters (silhouette 0.257207), supported by stability on all five independent samples and subsamples. This is a documented policy decision; the search winner remains unmodified. Detailed metrics and rationale are in `outputs/clustering/model_selection.json`, `outputs/clustering/search_results.json` and `docs/report_sections/clustering.md`.

## Evidence integrity and open handoffs

The 16 reduction records form eight unique CV/validation pairs; the three searches each enumerate ten candidates. The saved search files contain candidate parameters, fold scores, means, standard deviations, winners and runtimes. The independent evidence audit found unique IDs, complete pairs, approved grids, five fold scores on successful candidates, and agreement between each winner, tuned parameters and tuned CV metrics. No experimental CSV/JSON was regenerated or overwritten for this report.

Both regression and classification frozen selections agree with their completed final-test records on selected model and parameters. Regression `selection.json` intentionally retains `test_evaluated: false` as frozen selection evidence, while its separate final-test record says `true`; Mokhtar confirmed that these are different workflow stages and the selection must remain unchanged. Classification selection and final-test records say `true`, but `artifacts/classification/metadata.json` says `false`; its owner should reconcile that metadata through the documented artifact contract.

The selected model metadata is present under `artifacts/{regression,classification}/metadata.json`, including schema, model identity, feature columns and split hash; classification records threshold 0.5. Fitted `.joblib` pipelines are absent from this checkout, so this audit cannot compare checksums or run local inference smoke tests. Mokhtar reports that `artifacts/regression/best_pipeline.joblib` exists in his local environment and matches the committed SHA-256 metadata; it is intentionally excluded from Git. Hala needs that exported file for the live regression handoff. The classification owner must provide its selected pipeline and reconcile metadata status.

No final-test access occurred during this report update. Remaining integrity risks are retrospective booking-time feature assumptions documented in the leakage audit and the missing fitted pipeline binaries.

![Development-only comparison of saved primary metrics](../../outputs/comparisons/development_primary_metrics.png)

*The figure and CSV contain development records only. Lower MAE is better for regression; higher F1 is better for classification; clustering uses common-sample silhouette.*
