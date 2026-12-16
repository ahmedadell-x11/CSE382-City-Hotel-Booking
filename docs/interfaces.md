
# Shared Project Interfaces

## 1. Purpose

This document defines the shared software interfaces
used by the CSE382 City Hotel Booking Demand project.

All task owners must use these interfaces consistently
to preserve compatibility, reproducibility and
experimental integrity.

Shared foundation owner: Ahmed Adel Galal.

Changes to public interfaces must be coordinated with
the affected module owners before integration.

## 2. Configuration Management

Module: `src/utils/config.py`

### Complete Configuration

```python
load_config(path: str = "config.yaml") -> dict
```

Loads and validates the shared configuration and all
required task-specific configuration files.

Use this interface for complete application integration.

### Independent Task Configuration

```python
load_config_for_tasks(
    tasks: list[str],
    path: str = "config.yaml"
) -> dict
```

Loads the shared configuration and only the explicitly
requested task configurations.

Examples:

```python
from src.utils.config import load_config_for_tasks

config = load_config_for_tasks(["regression"])
config = load_config_for_tasks(["classification"])
config = load_config_for_tasks(["clustering"])
```

For dimensionality reduction experiments:

```python
config = load_config_for_tasks([
    "regression",
    "classification",
    "dimensionality_reduction",
])
```

For shared dataset preparation:

```python
config = load_config_for_tasks([])
```

Requested task settings are available in:

```python
config["task_settings"]
```

Missing or invalid requested configurations are rejected.

## 3. Dataset Loading

Module: `src/data/loader.py`

```python
load_data(config: dict) -> pd.DataFrame
```

Responsibilities:

- Read the configured original H2 dataset.
- Verify source dimensions and column names.
- Normalize missing-value representations.
- Normalize numerical and categorical data types.
- Assign original row identifiers.
- Calculate the source dataset SHA-256 checksum.

The returned DataFrame includes the 31 original source
columns and the additional `row_id` column.

Dataset metadata is available through DataFrame attributes:

```python
df.attrs["dataset_sha256"]
df.attrs["raw_row_count"]
df.attrs["source_column_count"]
```

The original dataset contains 79,330 records.

## 4. Data Cleaning

Module: `src/data/cleaning.py`

```python
clean_data(
    df: pd.DataFrame,
    config: dict
) -> pd.DataFrame
```

Responsibilities:

- Deterministic duplicate removal.
- Preservation of original row identifiers.
- Invalid numerical count handling.
- Supervised target validation.
- Preservation of missing values for later imputation.

Usage:

```python
from src.data.loader import load_data
from src.data.cleaning import clean_data

raw = load_data(config)
cleaned = clean_data(raw, config)
```

Verified H2 preparation results:

- Original records: 79,330.
- Duplicate records removed: 25,902.
- Retained records: 53,428.

Cleaning policy:

```text
deterministic_v1_drop_exact
```

Data cleaning does not perform statistical imputation,
categorical encoding or feature scaling.

## 5. Dataset Partitions

Module: `src/data/splits.py`

### Create or Verify Partitions

```python
create_splits(
    df: pd.DataFrame,
    config: dict
) -> dict
```

Generates the canonical dataset partitions from cleaned
records.

If valid and identical partitions already exist, they
are reused without rewriting their files.

Incomplete, corrupted or conflicting existing splits
are rejected.

### Load Existing Partitions

```python
load_splits(config: dict) -> dict
```

Returns:

```python
{
    "train": ...,
    "validation": ...,
    "test": ...,
    "manifest": ...
}
```

The training partition contains:

```text
row_id, cv_fold
```

The validation and test partitions contain:

```text
row_id
```

Canonical partition sizes:

| Partition | Records |
|---|---:|
| Training | 37,399 |
| Validation | 8,014 |
| Test | 8,015 |

The training partition contains five predefined
cross-validation folds numbered 0 through 4.

Canonical split checksum:

```text
48c94477bf56ce246d372cf80f73ec4f911017e6b7eed12bd24c53d8a1539fcd
```

Never manually modify or independently regenerate
the canonical split assignments.

## 6. Task-Specific Data Access

Module: `src/data/splits.py`

```python
get_task_data(
    task: str,
    split: str,
    config: dict
) -> tuple[pd.DataFrame, pd.Series | None]
```

Supported supervised tasks:

- regression
- classification

Supported supervised partitions:

- train
- validation
- test
- train_validation

Clustering supports only:

- all

Regression example:

```python
from src.data.splits import get_task_data

X_train, y_train = get_task_data(
    "regression",
    "train",
    config,
)

X_val, y_val = get_task_data(
    "regression",
    "validation",
    config,
)
```

Clustering example:

```python
X, y = get_task_data(
    "clustering",
    "all",
    config,
)

assert y is None
```

Returned features and supervised targets are aligned
using original row identifiers as their index.

Do not reset, shuffle or replace these indices before
canonical hyperparameter search.

The final test partition is locked by default.

Final supervised test access is permitted only after
model selection is frozen, using an explicitly
unlocked evaluation configuration.

## 7. Feature Schema

Module: `src/preprocessing/feature_schema.py`

```python
get_feature_columns(
    task: str,
    config: dict
) -> list[str]
```

Returns the approved raw input feature names in their
required order.

### Supervised Numerical Features

Both regression and classification use:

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

### Supervised Categorical Features

- ArrivalDateMonth
- Meal
- Country
- MarketSegment
- DistributionChannel
- IsRepeatedGuest
- ReservedRoomType

Both supervised tasks use 18 raw features.

IsRepeatedGuest is represented as a categorical
string rather than a continuous numerical feature.

### Clustering Features

Clustering uses the supervised feature schema except:

- ArrivalDateYear
- ArrivalDateWeekNumber
- ArrivalDateDayOfMonth
- Country

This produces 14 raw features.

Neither ADR nor IsCanceled is permitted as an input
feature for any task.

The original row identifier is retained as an index,
not as a model predictor.

Additional leakage-prone source variables are excluded
by the approved feature schemas.

## 8. Preprocessing Pipelines

Module: `src/preprocessing/pipelines.py`

### Preprocessor

```python
build_preprocessor(
    task,
    config,
    *,
    scale_numeric=True,
    dense_output=False
) -> ColumnTransformer
```

Numerical preprocessing:

- Median imputation.
- Optional StandardScaler.

Categorical preprocessing:

- Constant missing token.
- One-Hot Encoding.
- Previously unseen category handling.
- Infrequent-category grouping.

The configured missing token is:

```text
__MISSING__
```

The configured minimum category frequency is 10.

### Complete Model Pipeline

```python
build_model_pipeline(
    task,
    estimator,
    config,
    *,
    reducer=None,
    scale_numeric=True,
    dense_output=False
) -> Pipeline
```

Pipeline step names:

```text
preprocess
reducer       (optional)
model
```

Example:

```python
from sklearn.linear_model import Ridge
from src.preprocessing.pipelines import (
    build_model_pipeline,
)

pipeline = build_model_pipeline(
    "regression",
    Ridge(alpha=1.0),
    config,
)

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_val)
```

When required by a dimensionality reduction method,
request dense preprocessing output.

Data-dependent preprocessing and dimensionality
reduction must be fitted inside the supervised
training pipeline.

Do not fit the preprocessor on the complete dataset
before performing cross-validation.

## 9. Evaluation Metrics

Module: `src/evaluation/metrics.py`

### Regression

```python
regression_metrics(y_true, y_pred) -> dict
```

Returned keys:

```text
mae
mse
rmse
r2
```

Primary selection metric: MAE, minimized.

### Classification

```python
classification_metrics(
    y_true,
    y_pred,
    y_proba
) -> dict
```

Returned keys:

```text
accuracy
precision
recall
f1
roc_auc
pr_auc
confusion_matrix
```

The positive class is 1, representing cancellation.

The probability input must contain class-1
probabilities, not the complete two-column
predict_proba output.

Example:

```python
from src.evaluation.metrics import (
    classification_metrics,
)

y_pred = pipeline.predict(X_val)

class_index = list(pipeline.classes_).index(1)

y_proba = pipeline.predict_proba(X_val)[:, class_index]

metrics = classification_metrics(
    y_val,
    y_pred,
    y_proba,
)
```

PR-AUC is reported using Average Precision.

The confusion matrix follows:

```text
[[TN, FP], [FN, TP]]
```

Primary selection metric: positive-class F1, maximized.

### Clustering

```python
clustering_metrics(X, labels) -> dict
```

Returned keys:

```text
silhouette
davies_bouldin
n_clusters
cluster_sizes
```

The input must be a dense transformed numerical
feature matrix with aligned cluster labels.

Primary selection metric: Silhouette Score, maximized.

Use the agreed common clustering comparison sample
for fair comparisons between algorithms.

Undefined metrics are returned as None with an
appropriate warning where applicable.

## 10. Canonical Cross-Validation

Supervised experiments must use the saved training
fold assignments.

```python
from sklearn.model_selection import PredefinedSplit
from src.data.splits import load_splits

saved = load_splits(config)

train = saved["train"]

assert X_train.index.tolist() == (
    train["row_id"].tolist()
)

cv = PredefinedSplit(
    test_fold=train["cv_fold"].to_numpy()
)
```

Do not create independent random CV folds for
official model comparisons.

The shared hyperparameter search utility verifies:

- Canonical training row identifiers.
- Canonical row ordering.
- Canonical CV fold assignments.
- Training feature and target index alignment.
- Final test-set locking.

These checks do not independently verify every
supplied feature or target value.

## 11. Hyperparameter Search

Module: `src/tuning/search.py`

```python
run_search(
    pipeline: Pipeline,
    search_space: dict,
    X: pd.DataFrame,
    y: pd.Series,
    cv: PredefinedSplit,
    scoring: str,
    config: dict,
    *,
    method: str
) -> dict
```

Supported search methods:

```text
grid
random
```

Supported optimization scoring values:

| Task | Scoring |
|---|---|
| Regression | neg_mean_absolute_error |
| Classification | f1 |

Example:

```python
from src.tuning.search import run_search

result = run_search(
    pipeline,
    {"model__alpha": [0.1, 1.0, 10.0]},
    X_train,
    y_train,
    cv,
    "neg_mean_absolute_error",
    config,
    method="grid",
)
```

Search parameter names must include the `model__`
prefix.

Returned dictionary keys:

```text
best_params
best_cv_score
search_space
optimization_metric
cv_results
fit_seconds
```

Returned parameter names are unprefixed.

MAE is returned as a positive error value.

Each candidate record contains:

```text
params
mean_score
std_score
fold_scores
fit_seconds
status
reason
```

The search utility does not return a fitted final
model. The task owner must train the selected
configuration separately.

## 12. Experiment Logging

Module: `src/tuning/experiment_logger.py`

### Evaluation Results

```python
write_results(
    task: str,
    records: list[dict],
    config: dict
) -> None
```

Output:

```text
outputs/<task>/results.csv
```

Required CSV columns, in order:

```text
experiment_id
task
model
configuration
representation
preprocessing
parameters
evaluation_split
metrics
training_time
split_hash
seed
sample_id
```

The parameters and metrics fields contain
JSON-encoded dictionaries.

Experiment identifier format:

```text
task:model:configuration:representation:evaluation_split:sample_id
```

Example:

```text
regression:ridge:baseline:original:validation:supervised
```

Supported configuration identifiers:

```text
baseline
tuned
```

Supported representation identifiers:

```text
original
pca
lda
```

Preprocessing identifiers:

```text
schema_v1:scaled:sparse
schema_v1:scaled:dense
schema_v1:unscaled:sparse
schema_v1:unscaled:dense
```

Supervised evaluation scopes:

```text
cv
validation
test
```

Training-set metrics (`train`) are not accepted by this schema. Record them
separately as diagnostic outputs if needed. Final test evaluation remains
subject to the agreed authorization and model-selection lock.

Supervised sample identifier:

```text
supervised
```

Clustering evaluation scopes and sample identifiers:

| Evaluation scope | Sample identifier |
|---|---|
| cluster_sample | common_sample |
| cluster_full | full_data |

### Hyperparameter Search Results

```python
write_search_results(
    task: str,
    records: list[dict],
    config: dict
) -> None
```

Output:

```text
outputs/<task>/search_results.json
```

Required search record fields:

```text
task
model
representation
method
search_space
optimization_metric
best_params
best_cv_score
fit_seconds
split_hash
candidates
```

The candidate records are obtained from:

```python
result["cv_results"]
```

For example:

```python
record = {
    "task": "regression",
    "model": "ridge",
    "representation": "original",
    "method": "grid",
    "search_space": result["search_space"],
    "optimization_metric": result["optimization_metric"],
    "best_params": result["best_params"],
    "best_cv_score": result["best_cv_score"],
    "fit_seconds": result["fit_seconds"],
    "split_hash": saved["manifest"]["split_hash"],
    "candidates": result["cv_results"],
}
```

Clustering search uses the systematic method,
Silhouette Score as its optimization metric,
and the common comparison sample. Clustering
candidate records additionally contain metrics
and sample_id.

Clustering candidates do not use supervised
fold scores.

Every `split_hash` must contain exactly 64 lowercase hexadecimal characters.
For nonempty supervised records, both logging functions require
`config["split"]["directory"]/split_manifest.json` and match its canonical
`split_hash`. Clustering records instead carry the clustering sample hash
(format validation only) and do not require the supervised manifest.
The clustering owner must generate and verify sample identity according
to the handbook. Use the split-loading utility to verify the actual
supervised dataset and partition files.

Supervised search logging requires at least one successful (`status="ok"`)
candidate. A nonempty clustering search with no successful candidates may
be logged for diagnostics, provided `best_params` is `{}` and
`best_cv_score` is `null` (Python `None`). All candidate validation rules
still apply. This record does not establish a tuned model or a winner.
When successful candidates exist, the reported `best_params` and
`best_cv_score` must match an optimal
successful candidate: minimize MAE and maximize F1 or silhouette. Successful
scores and the reported best score must be finite numbers. Tied winners
are allowed within relative tolerance 1e-9 and absolute tolerance 1e-12.
Successful supervised candidate means and population standard deviations
must match their finite fold scores; successful clustering candidate means
must match their recorded silhouette scores.
Failed candidates cannot be reported as winners. Public signatures and
CSV/JSON field layouts are unchanged.

Both logging functions overwrite the complete
corresponding result file.

The caller must preserve all existing records
that should remain in that file.

NaN and Infinity are not valid stored JSON values.
Use None for undefined metrics and document the reason.

## 13. Booking Input Validation

Module: `src/app/input_validation.py`

```python
validate_booking(
    booking: dict,
    feature_columns: list[str]
) -> pd.DataFrame
```

Returns a validated one-row DataFrame containing
the 18 supervised input features in the supplied
metadata order.

Requirements:

- All expected raw feature keys must be present.
- Additional fields are rejected.
- Missing values may be represented by None.
- Numerical fields require valid numerical values.
- Numerical strings must be converted by the caller.
- Numerical count fields must be nonnegative integers.
- Arrival dates must satisfy calendar constraints.
- IsRepeatedGuest must represent 0 or 1.
- Ordinary unseen categorical values are supported.

The validator does not perform imputation,
encoding, scaling or prediction.

Example:

```python
from src.app.input_validation import validate_booking

X_input = validate_booking(
    booking,
    feature_columns,
)

prediction = pipeline.predict(X_input)
```

The application must use the actual saved fitted
pipeline for inference.

## 14. Shared Module Responsibilities

| Member | Shared interface usage |
|---|---|
| Ahmed Adel Galal | Maintains shared foundation and utilities |
| Ahmed Mokhtar Zahed | Regression data, pipelines, metrics, tuning and logging |
| Ahmed Medhat Fawzy | Classification data, pipelines, metrics, tuning and logging |
| Omar Medhat Hamdy | Clustering data, preprocessing, metrics and logging |
| Mohammed Hassan Mohammed | Dimensionality reduction, evaluation and model comparison |
| Hala Mostafa ElTaweel | Dataset analysis, booking validation and application integration |

## 15. Experimental Integrity Rules

All team members must:

1. Use the approved feature schemas.
2. Use the canonical saved supervised partitions.
3. Preserve row identifiers and target alignment.
4. Use the canonical predefined CV folds.
5. Fit supervised preprocessing within training pipelines.
6. Keep the final test set unused during model selection.
7. Preserve complete baseline and tuned experiment results.
8. Use standardized metric and logging interfaces.
9. Document configuration and methodology changes.
10. Avoid committing raw datasets or trained artifacts.

## 16. Interface Verification

Run the shared automated tests:

```powershell
python -m pytest tests/ -q
```

The previously verified foundation test suite contains
189 passing automated tests. The PR #4 follow-up adds five cases,
with an expected total of 194 tests subject to local verification.

Run the test suite locally using Python 3.12.0 before
requesting peer review on GitHub. Actions is disabled; previous remote CI
runs are historical evidence. The 189-test result was verified locally at
revision `15ce2cd`.

Task-specific module contracts and final application
commands will be documented and verified by the
respective module owners during team integration.
