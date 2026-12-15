# CSE382 — Shared Foundation, Data Preparation and Reproducibility

**Contributor:** Ahmed Adel Galal

**Role:** Project Foundation and Data Pipelines

**GitHub:** ahmedadell-x11

**Development branch:** `adel/foundation`

**Scope:** Milestone 1 and Milestone 2

## 1. Project Architecture

The project follows a modular Python architecture designed to support independent development and consistent integration of regression, classification, clustering, dimensionality reduction and application components.

Shared functionality is separated into reusable modules to avoid duplicated implementations and inconsistent experimental procedures.

| Module | Responsibility |
|---|---|
| `src/utils/config.py` | Configuration management and validation |
| `src/data/loader.py` | Dataset loading and schema verification |
| `src/data/cleaning.py` | Deterministic data cleaning |
| `src/data/splits.py` | Reproducible partitioning and task data access |
| `src/preprocessing/feature_schema.py` | Approved task-specific feature definitions |
| `src/preprocessing/pipelines.py` | Reusable preprocessing and model pipelines |
| `src/evaluation/metrics.py` | Standardized evaluation metrics |
| `src/tuning/search.py` | Supervised hyperparameter optimization |
| `src/tuning/experiment_logger.py` | Standardized experimental result storage |
| `src/app/input_validation.py` | Booking input validation |

The project uses centralized configuration settings, pinned dependencies and shared software interfaces.

Independent task configuration loading allows team members to develop their assigned modules without requiring unrelated task-specific configuration files. Strict full-project configuration loading remains available for complete system integration.

## 2. Dataset Description and Verification

The project exclusively uses the City Hotel (H2) dataset from the Hotel Booking Demand datasets.

The Resort Hotel (H1) dataset is excluded from the required experiments.

| Dataset property | Value |
|---|---:|
| Original observations | 79,330 |
| Original source variables | 31 |
| Regression target | ADR |
| Classification target | IsCanceled |
| Clustering target | None |

The dataset-loading module verifies the expected source dimensions and column names before processing.

Original source variable names are preserved to maintain consistency with the dataset documentation.

Each observation receives a unique original row identifier, `row_id`, which is preserved throughout data preparation and supervised partitioning.

The identifier is not used as a model predictor.

### Dataset Integrity

The SHA-256 checksum of the verified original H2 dataset is:

`6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`

Dataset checksums help ensure that all team members use the same original dataset.

## 3. Data Cleaning

The cleaning procedure is deterministic and does not involve fitting statistical transformations to the complete dataset.

### 3.1 Missing-Value Normalization

Missing-value representations, including empty strings and recognized null tokens, are normalized into consistent missing values.

Numerical and categorical data types are normalized according to the approved source schema.

Missing values are preserved for subsequent preprocessing rather than replaced during dataset cleaning.

### 3.2 Duplicate Removal

Exact duplicate source records are removed after source-value normalization.

The observation with the lowest original row identifier is retained when duplicate records are identified.

This prevents identical normalized source observations from being distributed across different supervised partitions.

| Cleaning property | Observations |
|---|---:|
| Original records | 79,330 |
| Removed exact duplicates | 25,902 |
| Retained records | 53,428 |
| Percentage removed | 32.65% |
| Percentage retained | 67.35% |

Original observation identifiers are preserved after duplicate removal.

The implemented cleaning policy is identified as `deterministic_v1_drop_exact`.

### 3.3 Invalid Values and Target Validation

Invalid numerical count values, including negative counts and non-integer counts where integers are expected, are converted into missing values.

The classification target must contain valid binary values.

The regression target must contain valid finite numerical values.

Invalid supervised targets are rejected rather than imputed.

Negative ADR values are flagged for investigation rather than automatically clipped.

### 3.4 Cleaning and Preprocessing Separation

Statistical imputation, categorical encoding and feature scaling are intentionally excluded from the cleaning stage.

These operations are performed within the preprocessing pipelines to prevent information from validation or test observations from influencing learned preprocessing parameters.

## 4. Dataset Partitioning

The cleaned dataset is partitioned using a stratified random splitting strategy based on the cancellation outcome, IsCanceled.

The random seed is fixed at 42.

| Partition | Intended proportion | Observations |
|---|---:|---:|
| Training | 70% | 37,399 |
| Validation | 15% | 8,014 |
| Final test | 15% | 8,015 |
| **Total** | **100%** | **53,428** |

Stratification preserves approximately consistent cancellation proportions across the supervised partitions.

The partitions serve different experimental purposes:

- **Training:** Model fitting and cross-validation.
- **Validation:** Model and representation comparison and selection.
- **Final test:** Held-out evaluation after model-selection decisions have been frozen.

The partition identifiers are saved in:

- `data/splits/train_indices.csv`
- `data/splits/validation_indices.csv`
- `data/splits/test_indices.csv`
- `data/splits/split_manifest.json`

The manifest stores dataset metadata, splitting settings, partition sizes and integrity checksums.

The verified canonical split checksum is:

`48c94477bf56ce246d372cf80f73ec4f911017e6b7eed12bd24c53d8a1539fcd`

### 4.1 Cross-Validation

Five predefined stratified cross-validation folds are generated exclusively within the training partition.

The fold assignments are saved alongside the original training row identifiers.

For supervised model optimization, each candidate configuration is evaluated using the same five canonical folds.

Preprocessing and model parameters are fitted independently within each cross-validation training fold.

This ensures that models are compared using consistent training and evaluation observations.

### 4.2 Partition Integrity

The implementation verifies:

- Complete coverage of the cleaned observations when creating partitions.
- Unique observation identifiers.
- Non-overlapping supervised partitions.
- Valid cross-validation fold assignments.
- Dataset and split checksums.
- Consistent manifest metadata.

Existing valid and identical partitions are reused without rewriting their files.

Incomplete, corrupted or conflicting existing partitions are rejected.

The overwrite-protection implementation was verified using the actual H2 dataset. Both the original file contents and modification timestamps remained unchanged.

## 5. Feature Selection

Task-specific feature schemas define the permitted raw model inputs.

Both supervised tasks use 18 input features. Clustering uses 14 input features.

### 5.1 Supervised Numerical Features

The regression and classification tasks use:

- LeadTime
- ArrivalDateYear
- ArrivalDateWeekNumber
- ArrivalDateDayOfMonth
- StaysInWeekendNights
- StaysInWeekNights
- Adults
- Children
- Babies
- PreviousCancellations
- PreviousBookingsNotCanceled

### 5.2 Supervised Categorical Features

The regression and classification tasks use:

- ArrivalDateMonth
- Meal
- Country
- MarketSegment
- DistributionChannel
- IsRepeatedGuest
- ReservedRoomType

IsRepeatedGuest is treated as a categorical binary variable rather than a continuous numerical variable.

### 5.3 Clustering Features

The clustering schema excludes the following additional features from the supervised feature list:

- ArrivalDateYear
- ArrivalDateWeekNumber
- ArrivalDateDayOfMonth
- Country

This produces eight numerical features and six categorical features.

Neither ADR nor IsCanceled is supplied as a clustering input.

### 5.4 Feature Schema Summary

| Task | Numerical | Categorical | Total |
|---|---:|---:|---:|
| Regression | 11 | 7 | 18 |
| Classification | 11 | 7 | 18 |
| Clustering | 8 | 6 | 14 |

The shared feature-schema implementation validates approved feature names and prevents the accidental inclusion of supervised targets, identifiers and excluded variables.

Detailed source-variable leakage justification is provided by the respective task owners in the consolidated leakage audit.

## 6. Preprocessing Methodology

The preprocessing implementation uses scikit-learn ColumnTransformer and Pipeline objects.

Numerical and categorical features are processed separately before being combined into model-ready numerical representations.

### 6.1 Numerical Preprocessing

Numerical preprocessing consists of:

1. Median imputation.
2. Optional standardization using StandardScaler.

Median imputation provides a replacement strategy that is less sensitive to extreme values than mean imputation.

Standardization is available for algorithms sensitive to feature scale.

### 6.2 Categorical Preprocessing

Categorical preprocessing consists of:

1. Constant-token imputation using `__MISSING__`.
2. One-Hot Encoding.
3. Infrequent-category grouping.
4. Support for previously unseen categorical values.

The configured minimum category frequency is 10.

Previously unseen ordinary categories are supported through the encoder's unknown-category handling.

### 6.3 Pipeline Architecture

The shared model pipeline contains the following steps:

`Raw features → Preprocessing → Optional dimensionality reduction → Model`

The preprocessing factory supports sparse and dense numerical representations.

Optional dimensionality reduction allows PCA and LDA to be incorporated into the same supervised training pipeline.

This architecture prevents supervised preprocessing and dimensionality reduction from being fitted independently on the complete dataset before cross-validation.

The regression and classification preprocessing pipelines were verified using the actual H2 training and validation partitions.

## 7. Shared Evaluation Metrics

Standardized metric functions were implemented to ensure consistent evaluation across different model families.

| Task | Evaluation metrics |
|---|---|
| Regression | MAE, MSE, RMSE and R² |
| Classification | Accuracy, precision, recall, F1, ROC-AUC, Average Precision and confusion matrix |
| Clustering | Silhouette Score, Davies–Bouldin Index, cluster count and cluster-size distributions |

The primary regression optimization metric is MAE.

The primary classification optimization metric is positive-class F1-score.

The primary clustering optimization metric is Silhouette Score.

Class 1 represents booking cancellation.

Classification PR-AUC is reported using Average Precision. Confusion matrices use the fixed class ordering of 0 followed by 1.

Undefined metrics are represented using null values with appropriate warnings where applicable, rather than inventing numerical scores.

## 8. Hyperparameter Optimization

The shared supervised hyperparameter search utility supports:

- GridSearchCV.
- RandomizedSearchCV.
- Predefined training cross-validation folds.
- Fixed random seed.
- Standardized candidate evaluation records.
- Failed-candidate reporting.

Randomized search uses a configured search limit of 12 candidates, or the number of available combinations if smaller.

Regression optimization minimizes MAE. Scikit-learn's negative MAE scores are converted into positive error values for reporting.

Classification optimization maximizes positive-class F1-score.

The search utility verifies that the supplied training row identifiers, row ordering and CV assignments exactly match the canonical saved training partition.

Incorrect fold assignments are rejected before model optimization.

A real H2 Ridge integration test confirmed that the additional canonical-fold safeguard preserved the previously observed search results. This test was performed to validate the shared utility and is not a substitute for the official regression experiments.

## 9. Experiment Logging

The shared experiment logger standardizes the storage of model evaluation and hyperparameter search results.

Evaluation records are stored in:

`outputs/<task>/results.csv`

Hyperparameter optimization records are stored in:

`outputs/<task>/search_results.json`

The logging implementation supports:

- Structured experiment identifiers.
- Baseline and tuned configurations.
- Original, PCA and LDA representations.
- Metric dictionaries.
- Candidate parameters and fold scores.
- Training and search runtimes.
- Canonical supervised split checksums, independent clustering sample hashes and separate sample identifiers.
- Failed-candidate documentation.
- Deterministic record ordering.
- Duplicate-record validation.

The logger overwrites complete result files rather than appending duplicate experiment records.

Nonfinite JSON values such as NaN and Infinity are rejected.

Following Mokhtar's independent R1 review of revision `aa32192`, the logger was strengthened to validate lowercase SHA-256 format and match nonempty supervised records' split hashes against the configured canonical manifest. Following Mohammed's PR #4 review, clustering records retain independent sample hashes with format validation only and do not require the supervised manifest. The clustering owner remains responsible for verifying sample identity. This checks recorded supervised identity, while the split loader verifies dataset and partition files. Search logging now requires the reported best parameters and finite score to match an optimal successful candidate, minimizing MAE or maximizing F1/silhouette. Ties are accepted within numerical tolerance. Successful supervised candidate means and population standard deviations must match finite fold scores; successful clustering candidate means must match recorded silhouette scores. Training metrics remain separate diagnostics; the shared supervised comparison schema is restricted to CV, validation and authorized final test evaluation. Public signatures and result field layouts remain unchanged.

Experiment owners remain responsible for supplying complete and scientifically valid result records.

## 10. Application Input Validation

A shared booking-validation module was implemented to support regression and classification inference.

The module checks:

- Required raw feature names.
- Missing and unexpected fields.
- Numerical and categorical data types.
- Numerical integer requirements.
- Nonnegative count values.
- Calendar ranges and date consistency.
- Binary repeated-guest values.
- Feature ordering.

All expected raw feature keys must be supplied, although their values may be null.

Missing values are preserved for preprocessing. Previously unseen ordinary categorical values are supported.

Valid inputs are converted into a one-row pandas DataFrame containing the 18 approved supervised features in the order required by model metadata.

Invalid inputs are rejected before inference.

The module was tested with a temporary Ridge pipeline trained on the actual H2 training partition. Valid inputs, missing values and unseen categories produced finite predictions, while invalid negative counts were correctly rejected.

This confirms foundation-level inference compatibility. Complete CLI integration must be verified separately.

## 11. Leakage Prevention

### 11.1 Train/Test Contamination

The shared foundation reduces train/test contamination through:

- Deterministic removal of exact normalized duplicate records.
- Stable original row identifiers.
- Disjoint supervised partitions.
- Saved canonical cross-validation assignments.
- Dataset and split checksum verification.
- Configuration-based final test locking.

Removing exact source duplicates does not guarantee the absence of related bookings or observations with identical selected predictor values. Such limitations should be acknowledged in the consolidated leakage audit.

### 11.2 Preprocessing Leakage

Statistical preprocessing is implemented using unfitted pipeline factories.

Median imputation, categorical encoding, category-frequency grouping and standardization are fitted using the appropriate supervised training observations.

During cross-validation, the complete pipeline is fitted within each training fold.

Optional dimensionality reduction must follow the same fitting boundaries.

### 11.3 Target and Lifecycle Leakage

Both supervised targets are excluded from model input schemas.

Outcome-dependent and potentially leakage-prone variables are excluded through the approved feature-selection policy.

The selected features assume that the required booking and historical customer information is available at the intended prediction point.

The retrospective nature of the source dataset means this availability assumption cannot always be independently verified.

### 11.4 Final Test Integrity

The final supervised test partition remains locked during ordinary development and hyperparameter optimization.

Final test evaluation must occur only after model-selection decisions have been frozen.

The configuration lock is a procedural safeguard rather than a security mechanism. Experimental discipline and the final evaluation controller remain necessary.

## 12. Automated Testing

The shared foundation includes automated tests for normal operation, invalid inputs and reproducibility safeguards.

| Testing component | Passing tests |
|---|---:|
| Configuration, dataset loading and cleaning | 17 |
| Dataset splitting and leakage safeguards | 17 |
| Feature schema and preprocessing | 37 |
| Evaluation metrics | 21 |
| Hyperparameter search and experiment logging | 55 |
| Booking input validation | 42 |
| **Total** | **189** |

All 189 foundation tests passed locally at revision `15ce2cd`, including 17 additional logger validation tests. Mokhtar independently reported 59 targeted tests and all 172 earlier foundation tests passing at revision `aa32192`, with no blocking findings. This review is distinct from final integrated verification. The PR #4 follow-up adds five test cases for clustering compatibility and candidate-score evidence, with an expected total of 194 subject to verification in the pinned environment.

The tests use controlled synthetic datasets, temporary files and mocked dependencies where appropriate.

The automated foundation test suite does not require the original H2 dataset or trained model files.

Additional actual-dataset integration checks verified:

- Dataset preparation and partition reproduction.
- Canonical split-overwrite protection.
- Reusable preprocessing pipelines.
- Canonical hyperparameter search.
- Rejection of incorrect fold assignments.
- Booking validation and temporary model inference.

## 13. Testing and Repository Collaboration

During foundation verification, GitHub Actions ran the automated test suite using Python 3.12.0 on Ubuntu 22.04 and Windows. Both operating-system jobs completed successfully.

The workflow used pinned dependencies and read-only repository permissions. CODEOWNERS and a pull request template were also implemented during the original development phase.

During repository access recovery, these optional automation and governance files were removed as a precautionary simplification. GitHub Support confirmed restoration of the repository owner's account on December 15, 2026. No particular project file was identified as the cause of the restriction. The team is returning to the original GitHub repository with Actions disabled and independent manual PR reviews supported by local tests. Verified Git bundles and Google Drive remain recovery backups.

The team retains individual branches, local tests, manual peer review and genuine Git contribution history. Complete integrated verification remains necessary.

## 14. Reproducibility Instructions

The development environment uses:

- Python 3.12.0.
- NumPy 1.26.4.
- pandas 2.2.3.
- SciPy 1.13.1.
- scikit-learn 1.5.2.
- Matplotlib 3.9.2.
- joblib 1.4.2.
- PyYAML 6.0.2.
- pytest 8.3.3.

The complete dependency specification is available in `requirements.txt`.

Installation, dataset download, checksum verification and exact foundation reproduction commands are documented in `README.md`.

Shared software interfaces are documented in `docs/interfaces.md`.

The automated tests can be executed using:

`python -m pytest tests/ -q`

The previously verified foundation test count is 189; the expected count after the PR #4 follow-up is 194, subject to local verification.

The final model-training, artifact-generation and application execution commands must be verified after team integration.

Trained artifacts are generated locally and excluded from the submitted ZIP.

## 15. Individual Contribution

Ahmed Adel Galal contributed the shared project architecture, repository structure, dependency management, configuration system, dataset loading and cleaning, canonical partitioning, approved feature schemas and reusable preprocessing pipelines.

Additional technical contributions include standardized evaluation metrics, supervised hyperparameter optimization, deterministic experiment logging, input validation, automated tests, continuous integration and repository governance.

Peer-review feedback was addressed through five major improvements:

1. Independent task configuration loading.
2. Protection against conflicting split regeneration.
3. Verification of canonical training row identifiers and cross-validation assignments.
4. Task-aware split checksum validation in the experiment logger, preserving independent clustering sample hashes.
5. Validation of optimal successful search candidates against reported best parameters and scores, including consistency with fold-score statistics or silhouette.

The contributor also prepared reproducibility documentation and shared software interface documentation.

The earlier documentation checkpoint recorded 27 individual development commits. Subsequent local commits include `aa32192` (workflow simplification) and `15ce2cd` (logger integrity improvements). The final contribution count must be derived from the actual submitted history rather than inferred from this checkpoint.

Final contribution evidence and the submitted commit revision must be updated when preparing the complete project submission.

Original repository (restored collaboration location):

https://github.com/ahmedadell-x11/CSE382-City-Hotel-Booking

The repository owner's access has been restored. Final collaborator access, integrated results and the submitted revision remain to be verified.

## 16. Limitations and Integration Status

The shared foundation and reusable utilities have been implemented and tested.

Foundation-level verification does not independently establish the correctness of every task-specific model experiment or the complete integrated application.

Remaining verification includes compatibility with all task-owner implementations, final CLI integration, the complete team test suite, final model-selection integrity and exact submission reproduction commands.

Any remaining shared foundation defects identified during integration must be corrected by the responsible module owner.

## 17. References

António, N., de Almeida, A., and Nunes, L. (2019). Hotel booking demand datasets. Data in Brief, 22, 41–49.

Original publication:

https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/

H2 dataset source:

https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv

CSE382 End-to-End Machine Learning Project Requirements.

CSE382 Corrected Team Project Handbook, implementation contract version 1.1.