# CSE382 City Hotel Booking — Final Project Report

**Project:** City Hotel Booking Demand analysis and prediction
**Dataset:** H2 — City Hotel
**Integrated evidence revision:** `aaf22f3`
**Report scope:** Integrated task results, evaluation, application handoff and experimental integrity

## Executive summary

The integrated repository contains completed EDA, regression, cancellation classification, clustering, PCA/LDA, and application work. Supervised results use the canonical train/validation/test split (37,399 / 8,014 / 8,015 rows) and split hash `48c94477bf56ce246d372cf80f73ec4f911017e6b7eed12bd24c53d8a1539fcd`. Model selection is based on validation evidence; the saved final-test results are reported as final estimates and do not revise the frozen selections.

The selected regression model is tuned original-feature Random Forest (validation MAE 11.305547; final-test MAE 10.561915, RMSE 18.292684, R² 0.814195). The selected classifier is tuned original-feature Random Forest at threshold 0.5 (validation F1 0.605053; final-test F1 0.603332, ROC AUC 0.802514, PR AUC 0.641186). Selection records, final-test records and artifact metadata are preserved separately.

PCA increased Ridge validation MAE from 17.034244 to 19.440775 at baseline and 19.440671 when tuned. For Logistic Regression, baseline PCA and LDA validation F1 were 0.335530 and 0.398778, compared with 0.388278 on original features. Tuned PCA and LDA validation F1 were 0.536745 and 0.550052; these reduced-representation experiments do not replace the selected original-feature classifier.

Clustering compares K-Means, GMM and Agglomerative on a shared 5,000-row sample with adjusted preprocessing. The approved Agglomerative selection is Ward/Euclidean with two clusters (silhouette 0.257207), supported by stability and cluster-size checks. Complete/Manhattan had a higher raw silhouette (0.314362) but failed the stability-supported eligibility rationale. Full-data K-Means is recorded separately.

## Task results and source sections

| Task | Summary | Evidence and detailed report |
|---|---|---|
| Data preparation and EDA | Cleaned H2 data, quality checks, feature summaries and plots | [EDA](../docs/report_sections/eda.md), [data preparation](../docs/report_sections/adel_data_preparation.md), `outputs/eda/` |
| Regression | Three baseline and three tuned original-feature models; frozen Random Forest selection; final test recorded | [Regression report](../docs/report_sections/regression.md), `outputs/regression/results.csv`, `search_results.json`, `selection.json`, `final_test_evaluation.json` |
| Classification | Three baseline and three tuned original-feature models; frozen Random Forest selection; final test recorded | [Classification report](../docs/report_sections/classification.md), `outputs/classification/results.csv`, `search_results.json`, `selection.json`, `final_test_evaluation.json` |
| Clustering | Three baseline and three optimized common-sample results; separate full-data K-Means; Ward selection justified by stability | [Clustering report](../docs/report_sections/clustering.md), [supplement](../docs/report_sections/clustering_supplementary.md), `outputs/clustering/` |
| PCA/LDA and comparison | Eight complete reduction CV/validation pairs and three searches; 46-row development comparison excludes test rows | [Evaluation and PCA/LDA](../docs/report_sections/evaluation_dimensionality_reduction.md), [`development_primary_metrics.csv`](../outputs/comparisons/development_primary_metrics.csv), [`development_primary_metrics.png`](../outputs/comparisons/development_primary_metrics.png) |
| Application | CLI supports preparation, analysis, training/comparison and prediction; checksum validation is applied to supplied fitted artifacts | [Application report](../docs/report_sections/application.md), `src/app/`, `tests/test_app.py`, `tests/test_artifact_verification.py` |

## Experimental protocol and integrity

The [experimental protocol](../docs/report_sections/experimental_protocol.md) documents canonical splits, folds, search and selection rules, transformation boundaries, and final-test protections. The [experimental integrity audit](../docs/leakage/experimental_integrity.md) records feature restrictions, evidence checks, selection contracts, clustering stability rationale, and the remaining limitations.

Regression `selection.json` intentionally keeps `test_evaluated: false` as frozen pre-evaluation evidence; its separate completed test record says `true`. This is the confirmed regression workflow contract. Classification selection, test record and current artifact metadata all say `true`. Neither frozen selection should be changed using test results.

Fitted `.joblib` models are intentionally excluded from Git. Mokhtar reports that the handbook-required regression `best_pipeline.joblib` exists locally and matches the committed metadata checksum. The model owners must make their matching local fitted artifacts available to Hala for the live demonstration; this checkout does not contain the binaries for an independent checksum comparison or local prediction smoke test. Retrospective booking data also cannot prove that every predictor reflects information available at initial booking creation.

## Reproduction and verification

Use the commands in the [project README](../README.md), task reports and shared configuration. The full test suite was run after the latest integrated application changes: **827 passed, 5 skipped, 264 warnings**. The five skips require locally generated clustering artifacts. `python -m pip check` reported no broken requirements and `git diff --check` passed. The warnings are dependency deprecations from Matplotlib/PyParsing.
