# Experimental Protocol

**Project:** CSE382 — City Hotel Booking Demand
**Author:** Mohammed Hassan Mohammed
**Responsibility:** PCA/LDA, Evaluation and Experimental Integrity
**Document:** Agreed experimental protocol; execution status recorded in Section 8

## 1. Dataset Partitioning and Reproducibility

All supervised experiments use the canonical City Hotel (H2) dataset partitions established by the shared project foundation.

Exact duplicate source records are removed before partitioning according to the deterministic cleaning policy. The retained dataset contains 53,428 records.

### 1.1 Dataset Partitions

| Partition | Ratio | Number of Records |
|---|---:|---:|
| Training | 70% | 37,399 |
| Validation | 15% | 8,014 |
| Testing | 15% | 8,015 |
| Total | 100% | 53,428 |

The training partition is used for model fitting and cross-validation. The validation partition is used for model comparison and selection. The final test partition is reserved for evaluation after model-selection decisions have been frozen.

### 1.2 Stratification and Random Seed

The canonical partitions are generated using stratified random splitting based on the `IsCanceled` target variable, with a fixed random seed of 42.

Stratification preserves approximately equivalent cancellation-class proportions across the training, validation and test partitions.

### 1.3 Canonical Partition Integrity

The official partition files are:

- `data/splits/train_indices.csv`
- `data/splits/validation_indices.csv`
- `data/splits/test_indices.csv`
- `data/splits/split_manifest.json`

All supervised experiments must reuse these saved partitions. Independent partition regeneration is prohibited during ordinary experiment development.

### 1.4 Reproducibility Information

| Parameter | Value |
|---|---|
| Random seed | 42 |
| Feature schema version | 1 |
| Cross-validation folds | 5 |
| Cleaning policy | deterministic_v1_drop_exact |
| Splitting strategy | stratified_random |

**Dataset SHA-256:**

`6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`

**Canonical split SHA-256:**

`48c94477bf56ce246d372cf80f73ec4f911017e6b7eed12bd24c53d8a1539fcd`

Dataset and partition integrity must be verified through the shared foundation utilities before conducting experiments.

Using identical canonical partitions ensures a consistent experimental basis for comparisons between original and reduced feature representations.
## 2. Cross-Validation Protocol

All supervised model experiments use the five canonical cross-validation folds established by the shared foundation.

Cross-validation is performed exclusively within the training partition, which contains 37,399 records.

### 2.1 Fold Generation

The canonical folds are generated using stratified five-fold cross-validation with the following settings:

| Parameter | Value |
|---|---|
| Method | StratifiedKFold |
| Number of folds | 5 |
| Shuffle | True |
| Random seed | 42 |
| Stratification variable | IsCanceled |

Fold assignments are persisted in `data/splits/train_indices.csv` through the `row_id` and `cv_fold` columns.

All supervised experiments must reuse these assignments rather than independently generate new cross-validation folds.

### 2.2 Evaluation Procedure

During each cross-validation iteration, four folds are used for model fitting and the remaining fold is used for evaluation. This process is repeated until each fold has served as the evaluation fold exactly once.

The individual fold scores, mean score and population standard deviation are recorded to assess predictive performance and consistency.

### 2.3 Transformation Boundaries

All data-dependent transformations, including imputation, categorical encoding, scaling, PCA and LDA, must be fitted exclusively within each cross-validation training fold.

These fitted transformations are then applied to the corresponding evaluation fold without refitting.

Original and reduced-feature experiments must use identical canonical fold assignments to ensure fair comparison.

The independent validation and final test partitions must not participate in cross-validation or hyperparameter search.
## 3. Evaluation Metrics

All model experiments must use the shared evaluation functions implemented in `src/evaluation/metrics.py` to ensure consistent metric definitions and comparable results.

### 3.1 Regression Evaluation

Regression experiments predict the Average Daily Rate (`ADR`) and report the following metrics:

| Metric | Optimization Direction |
|---|---|
| Mean Absolute Error (MAE) | Minimize |
| Mean Squared Error (MSE) | Minimize |
| Root Mean Squared Error (RMSE) | Minimize |
| Coefficient of Determination (R²) | Maximize |

MAE is the primary regression selection metric. The remaining metrics provide supplementary information about prediction accuracy and error distribution.

### 3.2 Classification Evaluation

Classification experiments predict booking cancellation (`IsCanceled`), where class 1 represents cancellation and class 0 represents non-cancellation.

The following metrics are recorded:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC, implemented using average precision.
- Confusion matrix.

The F1-score of the positive cancellation class is the primary classification selection metric.

ROC-AUC and average precision are calculated using predicted class-1 probabilities rather than hard class predictions.

### 3.3 Clustering Evaluation

Clustering experiments are evaluated using:

- Silhouette score.
- Davies-Bouldin index.
- Number of resulting clusters.
- Cluster sizes.

Silhouette score is the primary clustering optimization metric and is maximized.

The Davies-Bouldin index provides supplementary information about clustering quality and is minimized.

Clustering comparisons must use the agreed common comparison sample and consistent evaluation representation.

### 3.4 Metric Consistency

All experiments must reuse the shared metric implementations without introducing inconsistent alternative definitions.

Supervised model selection must be based on the primary validation metric. Cross-validation results provide supporting evidence and are used for hyperparameter optimization.

Undefined metrics must be represented explicitly rather than replaced with misleading numerical values.

Regression, classification and clustering metrics must be interpreted within their respective tasks rather than used to rank unrelated machine learning objectives directly.
## 4. Baseline and Tuned Model Comparison

### 4.1 Baseline Experiments

Each supervised model is initially evaluated using the predefined baseline hyperparameters established in its task configuration.

Baseline experiments provide reference performance before hyperparameter optimization or dimensionality reduction.

### 4.2 Hyperparameter Optimization

Hyperparameter optimization must use the shared search utility implemented in `src/tuning/search.py` and the canonical five-fold cross-validation assignments.

Grid search or randomized search is performed according to the approved task-specific search configuration.

Regression optimization minimizes mean cross-validation MAE, whereas classification optimization maximizes the positive-class F1-score.

All candidate parameters, individual fold scores, mean scores, standard deviations, runtimes and failed configurations must be recorded using the shared experiment logger.

Neither the independent validation partition nor the final test partition may participate in hyperparameter search.

### 4.3 Representation Comparison

The following supervised representation experiments are required:

| Model | Representation |
|---|---|
| Ridge Regression | Original |
| Ridge Regression | PCA |
| Logistic Regression | Original |
| Logistic Regression | PCA |
| Logistic Regression | LDA |

Controlled baseline representation comparisons must preserve the model family, baseline hyperparameters, feature schema, canonical dataset partitions, cross-validation folds and evaluation metrics.

Dimensionality reduction must be the principal experimental difference between the compared configurations.

If reduced representations are considered for deployment, their hyperparameters must be optimized using the same task-specific search space and validation policy.

### 4.4 Experimental Interpretation

Representation comparisons must consider predictive performance, retained dimensionality and computational cost.

Dimensionality reduction is not assumed to improve prediction performance. Conclusions must be supported by actual recorded experimental results, including any observed performance degradation or information loss.## 5. Model Selection and Tie-Breaking

### 5.1 Selection Criteria

Hyperparameter optimization and final model selection are separate experimental stages.

Hyperparameter optimization uses the canonical training cross-validation folds. Final supervised model selection uses the independent validation partition.

The primary selection criteria are:

| Task | Selection Metric | Direction |
|---|---|---|
| Regression | Validation MAE | Minimize |
| Classification | Validation F1-score | Maximize |

Only eligible configurations with complete and valid evaluation records may participate in model selection.

### 5.2 Deterministic Tie-Breaking

When multiple configurations achieve identical primary validation scores, the following selection priority applies:

1. Prefer the configuration with the better cross-validation score for the corresponding primary metric.
2. Prefer a baseline configuration over a tuned configuration.
3. Apply deterministic lexicographic ordering using model ID, representation and configuration.

The same selection procedure must be applied consistently to original and reduced-feature representations.

### 5.3 Frozen Model Selection

The `freeze_selection(task, config)` function in `src/evaluation/comparison.py` is responsible for validating candidate records, applying the selection criteria and persisting the selected configuration.

The function must operate exclusively on cross-validation and validation records.

Selection records are stored in:

- `outputs/regression/selection.json`
- `outputs/classification/selection.json`

Each record contains the task, selection criterion, selected model, configuration, representation, parameters and final-test evaluation status.

The `test_evaluated` field is initially set to `false`.

Reduced representations are eligible for deployment only when their fitted dimensionality reduction transformations and required metadata are available.

### 5.4 Selection Integrity

Model selection must be frozen before accessing the final test partition.

All required completed configurations are evaluated during the authorized final-test stage without revising the frozen selection.

Validation records must not be overwritten after selection, and final test results must never be used to alter the selected model, representation, hyperparameters or preprocessing decisions.
## 6. Data Leakage and Transformation Boundaries

### 6.1 Feature Leakage Prevention

All experiments must use the approved task-specific feature schemas implemented in the shared foundation.

Target variables, prohibited identifiers and features containing unavailable post-booking information must be excluded from predictive inputs according to the approved schemas.

Task-specific feature restrictions must be preserved when constructing original, PCA and LDA representations.

### 6.2 Preprocessing Boundaries

All data-dependent preprocessing operations must be fitted exclusively on the appropriate training data.

These operations include:

- Missing-value imputation.
- Categorical encoding.
- Rare-category handling.
- Numerical scaling.
- Principal Component Analysis.
- Linear Discriminant Analysis.

Validation and test data must be transformed using previously fitted preprocessing objects without refitting.

### 6.3 Cross-Validation Integrity

During cross-validation, preprocessing, dimensionality reduction and model fitting must occur independently within each training fold.

Fitted transformations must be applied to the corresponding evaluation fold without using its features or targets during fitting.

Globally fitting preprocessing or dimensionality reduction before cross-validation is prohibited.

### 6.4 Dimensionality Reduction Integrity

PCA must be fitted using training features only.

LDA must be fitted using training features and their corresponding training class labels only.

Dimensionality reduction must remain integrated within the supervised machine learning pipeline to preserve correct fitting boundaries during training, cross-validation and inference.

### 6.5 Clustering Isolation

Unsupervised clustering must follow its separately defined sampling and preprocessing protocol.

Clustering outputs fitted using all eligible records must not be introduced into supervised experiments or model-selection decisions.

### 6.6 Leakage Verification

Experimental integrity must be verified through feature-schema inspection, canonical partition validation, pipeline inspection, automated testing and independent review.

Any discovered leakage risk must be documented and corrected before the affected experimental results are accepted.
## 7. Final Test Protection and Experimental Reproducibility

### 7.1 Final Test Access

The canonical final test partition contains 8,015 records and must remain inaccessible during ordinary model development, hyperparameter optimization and model selection.

The configuration setting `final_test_locked` must remain enabled throughout these activities.

### 7.2 Authorized Final Evaluation

Final supervised evaluation may occur only after:

1. Required training and validation experiments have been completed.
2. Candidate results have been validated.
3. Model selection has been frozen in the corresponding `selection.json` file.
4. The selection record confirms that final test evaluation has not previously been completed.

All required completed configurations are refitted using the combined training and validation partitions, containing 45,413 records, and evaluated during the authorized final-test stage.

The selected configuration must remain unchanged regardless of the observed test performance.

### 7.3 Final Evaluation State

The final-test workflow must verify that `test_evaluated` is initially `false`.

After successful completion, the separate final-test record must report `test_evaluated: true`. The frozen selection remains unchanged when its task contract treats it as immutable pre-evaluation evidence; task-specific status metadata must follow the corresponding finalization contract.

Subsequent evaluation requests must display previously saved results or reject repeated final-test execution according to the agreed implementation contract.

Any evaluation failure must be documented rather than concealed.

### 7.4 Reproducibility Requirements

All experiments must preserve:

- Canonical dataset partitions and cross-validation assignments.
- Approved feature schemas.
- Fixed random seeds.
- Recorded hyperparameter configurations.
- Consistent evaluation metrics.
- Measured training runtimes.
- Dataset and sample identity checksums.
- Documented software dependencies.
- Saved experimental results and fitted pipeline artifacts where required.

### 7.5 Protocol Compliance

All project contributors must follow the agreed experimental methodology when implementing and evaluating their assigned machine learning tasks.

Experimental conclusions must be based on actual reproducible results. Missing results, failed experiments and methodological limitations must be explicitly documented.

Compliance with this protocol will be verified through automated testing, independent code reviews and preliminary and final leakage audits.

## 8. Repository Execution Status (December 2026)

The current saved repository evidence includes complete regression and classification baseline/tuned CV-validation pairs, three searches per supervised task, and frozen original-feature Random Forest selections. Both tasks have authorized final-test records for 8,015 rows. These test results are descriptive and do not alter the frozen selections. Regression's frozen selection intentionally records `test_evaluated: false` as pre-evaluation evidence, while its separate completed test record says `true`; Mokhtar confirmed this workflow contract. Classification's selection and test record say `true`, while its artifact metadata says `false`; the classification owner should reconcile that metadata without changing measured evidence.

The dimensionality-reduction task has eight complete CV-validation pairs and three saved searches for the controlled Ridge and Logistic Regression original/PCA/LDA comparisons. Clustering has six common-sample records, three searches and a separate full-data K-Means result. Its approved Ward-Euclidean Agglomerative selection is stability-supported even though Complete-Manhattan has the higher raw search silhouette; both records and the decision rationale remain preserved.

The fitted regression and classification pipeline files referenced by metadata are not present in this checkout. Consequently, this audit cannot independently compare artifact checksums or run local prediction smoke tests. Mokhtar reports that the handbook-required regression `best_pipeline.joblib` was exported locally and its checksum matches committed metadata; it is intentionally excluded from Git. Hala needs access to that exact file, and the classification owner must supply its matching fitted artifact and reconcile metadata status. The retrospective booking-time feature assumption remains a documented limitation.
