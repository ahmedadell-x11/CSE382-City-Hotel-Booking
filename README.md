
# CSE382 — City Hotel Booking Demand

## Project Overview

An end-to-end machine learning project developed for CSE382.

The project uses the City Hotel (H2) booking demand dataset
to implement the following machine learning tasks:

- **Regression:** Average Daily Rate (ADR) prediction.
- **Classification:** Booking cancellation prediction (IsCanceled).
- **Clustering:** Discovery of booking and customer segments.
- **Dimensionality Reduction:** PCA and LDA experiments.
- **Hyperparameter Optimization:** Baseline versus tuned model comparisons.
- **Deployment:** Saved machine learning pipelines and command-line inference.

## Team Members

| Name | Responsibility | Development Branch |
|---|---|---|
| Ahmed Adel Galal | Project Foundation, Data Pipelines, Shared Utilities and Testing | `adel/foundation` |
| Ahmed Mokhtar Zahed | Regression | `mokhtar/regression` |
| Ahmed Medhat Fawzy | Classification | `fawzy/classification` |
| Omar Medhat Hamdy | Clustering | `omar/clustering` |
| Mohammed Hassan Mohammed | PCA/LDA, Evaluation and Experimental Integrity | `mohammed/evaluation-pca-lda` |
| Hala Mostafa ElTaweel | EDA, Application and Integration | `hala/eda-app` |

## Repository

Active team repository:
https://github.com/ahmedadell-x11/CSE382-City-Hotel-Booking

GitHub Support confirmed restoration of the repository owner's account on
December 15, 2026. The original repository is the primary collaboration
location. Individual collaborator access must be verified separately. Record
the active GitHub URL and submitted commit SHA before final submission.

## Repository Structure

| Directory / File | Purpose |
|---|---|
| `config/` | Task-specific configurations |
| `config.yaml` | Shared project configuration |
| `data/` | Raw dataset and canonical split indices |
| `src/` | Modular Python implementation |
| `artifacts/` | Locally generated trained pipelines and models |
| `outputs/` | Evaluation results, figures and experiment tables |
| `examples/` | Example booking inputs |
| `tests/` | Automated software tests |
| `docs/` | Shared interfaces and technical documentation |
| `reports/` | Milestone progress report and final report |
| `requirements.txt` | Pinned Python dependencies |
| `README.md` | Project setup and reproducibility instructions |

## Development Environment

The project uses:

- Python 3.12.0.
- Git and GitHub.
- Pinned dependencies in `requirements.txt`.
- Fixed random seed: 42.

### Windows PowerShell Setup

For a new member without an existing local repository, clone the original
repository after the updated foundation has been merged into `develop`:

```powershell
git clone -b develop https://github.com/ahmedadell-x11/CSE382-City-Hotel-Booking.git
cd CSE382-City-Hotel-Booking
```

Members with existing local work must keep their repository and commits.
Do not clone over an existing directory. See Git Collaboration Workflow below.

Verify that Python 3.12.0 is installed:

```powershell
python --version
```

Create the virtual environment if it does not already exist:

```powershell
python -m venv .venv
```

Use `.\.venv\Scripts\python.exe` directly for the following commands;
activation and execution-policy changes are not required. Throughout this
README, `python` means the project virtual environment interpreter (either
activated or invoked by its explicit path).

Install and verify the project dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

## Dataset

The project uses the Hotel Booking Demand — City Hotel (H2)
dataset exclusively.

The Resort Hotel (H1) dataset is not included in the
required experiments.

### Dataset Summary

| Property | Value |
|---|---:|
| Original records | 79,330 |
| Original source columns | 31 |
| Exact duplicates removed | 25,902 |
| Cleaned records | 53,428 |
| Regression target | ADR |
| Classification target | IsCanceled |
| Clustering target | None |

### Dataset Reference

Nuno António, Ana de Almeida, and Luís Nunes.
"Hotel booking demand datasets."
Data in Brief, Volume 22, 2019, pp. 41–49.

Original publication:

https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/

### Dataset Download

Download the original H2 dataset using PowerShell:

```powershell
New-Item -ItemType Directory -Path "data/raw" -Force

Invoke-WebRequest -Uri "https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv" -OutFile "data/raw/H2.csv"
```

The raw dataset is excluded from Git tracking.

Verify the downloaded dataset checksum:

```powershell
Get-FileHash data/raw/H2.csv -Algorithm SHA256
```

Expected SHA-256:

```text
6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4
```

### Data Cleaning

The shared data preparation pipeline performs:

- Verification of the original dataset dimensions and schema.
- Missing-value normalization.
- Numerical and categorical type normalization.
- Deterministic removal of exact duplicate source records.
- Conversion of invalid numerical counts into missing values.
- Validation of supervised target values.
- Preservation of original row identifiers.

Missing-value imputation, categorical encoding and numerical
scaling are performed inside the preprocessing pipelines
rather than during dataset cleaning.

## Reproducible Dataset Splits

The supervised tasks use stratified random splitting
based on IsCanceled, with random seed 42.

| Partition | Ratio | Records |
|---|---:|---:|
| Training | 70% | 37,399 |
| Validation | 15% | 8,014 |
| Final test | 15% | 8,015 |
| Total | 100% | 53,428 |

Five predefined stratified cross-validation folds are
stored within the training partition.

The canonical split files are tracked in `data/splits/`:

- `train_indices.csv`
- `validation_indices.csv`
- `test_indices.csv`
- `split_manifest.json`

Canonical split SHA-256:

```text
48c94477bf56ce246d372cf80f73ec4f911017e6b7eed12bd24c53d8a1539fcd
```

### Verify Existing Splits

```powershell
python -c "from src.utils.config import load_config_for_tasks; from src.data.splits import load_splits; s = load_splits(load_config_for_tasks([])); print(s['manifest'])"
```

### Reproduce and Verify Dataset Preparation

The following command loads the original dataset,
performs deterministic cleaning, and reproduces the
canonical partition assignments:

```powershell
@'
from src.utils.config import load_config_for_tasks
from src.data.loader import load_data
from src.data.cleaning import clean_data
from src.data.splits import create_splits

config = load_config_for_tasks([])

raw = load_data(config)

cleaned = clean_data(raw, config)

splits = create_splits(cleaned, config)

print("Original records:", len(raw))
print("Cleaned records:", len(cleaned))
print("Training:", len(splits["train"]))
print("Validation:", len(splits["validation"]))
print("Test:", len(splits["test"]))
print("Split hash:", splits["manifest"]["split_hash"])
'@ | python -
```

Expected output:

```text
Original records: 79330
Cleaned records: 53428
Training: 37399
Validation: 8014
Test: 8015
Split hash: 48c94477bf56ce246d372cf80f73ec4f911017e6b7eed12bd24c53d8a1539fcd
```

Identical existing partitions are reused without
rewriting their files.

Incomplete, corrupted or conflicting existing
partitions are rejected.

Do not manually modify or delete the canonical
split files.

## Configuration Management

The shared configuration is stored in `config.yaml`.

Task-specific configurations are stored in:

- `config/regression.yaml`
- `config/classification.yaml`
- `config/clustering.yaml`
- `config/dimensionality_reduction.yaml`

### Complete Configuration

```python
from src.utils.config import load_config

config = load_config()
```

This requires all task-specific configuration files
to be available and valid.

### Independent Task Configuration

Individual task developers can load only the
configuration files required by their task.

```python
from src.utils.config import load_config_for_tasks

config = load_config_for_tasks(["regression"])
```

### Shared Configuration Only

```python
from src.utils.config import load_config_for_tasks

config = load_config_for_tasks([])
```

This allows foundation and dataset preparation
operations to execute independently of unfinished
task-specific configurations.

## Shared Foundation Modules

| Module | Responsibility |
|---|---|
| `src/utils/config.py` | Configuration loading and validation |
| `src/data/loader.py` | Dataset loading and source verification |
| `src/data/cleaning.py` | Deterministic dataset cleaning |
| `src/data/splits.py` | Canonical partitions and task data access |
| `src/preprocessing/feature_schema.py` | Approved feature definitions |
| `src/preprocessing/pipelines.py` | Reusable preprocessing and model pipelines |
| `src/evaluation/metrics.py` | Standardized evaluation metrics |
| `src/tuning/search.py` | Reproducible hyperparameter optimization |
| `src/tuning/experiment_logger.py` | Standardized experiment storage |
| `src/app/input_validation.py` | Raw booking input validation |

## Preprocessing

The shared preprocessing pipelines support:

- Median imputation for numerical features.
- Constant-token imputation for categorical features.
- One-Hot Encoding.
- Handling of previously unseen categorical values.
- Grouping of infrequent categories.
- Optional numerical standardization.
- Sparse and dense numerical representations.
- Integration of dimensionality reduction and model estimators.

Supervised preprocessing is fitted on the appropriate
training partition or training fold only.

The approved raw feature schemas contain:

| Task | Input Features | Target |
|---|---:|---|
| Regression | 18 | ADR |
| Classification | 18 | IsCanceled |
| Clustering | 14 | None |

## Experimental Integrity

The shared foundation implements the following safeguards:

- Deterministic dataset cleaning.
- Original row identifier preservation.
- Disjoint training, validation and test partitions.
- Dataset and partition checksum verification.
- Protection against conflicting split regeneration.
- Canonical training row ID and CV fold verification.
- Task-specific feature schemas.
- Exclusion of supervised targets from model inputs.
- Exclusion of identified leakage-prone features.
- Preprocessing fitted within training pipelines.
- Final test-set locking during ordinary development.
- Consistent evaluation metrics.
- Deterministic experiment result storage.
- Task-aware SHA-256 validation: supervised records must match the canonical partition hash; clustering records carry independent sample hashes validated for format.
- Validation that search winners match optimal successful candidates and that successful candidate scores match fold-score statistics or silhouette.

Training-set metrics may be recorded separately as diagnostics; they are
not part of the official supervised results schema (`cv`, `validation`, `test`).

The final supervised test set must remain unused for
model selection and hyperparameter optimization.

Final test evaluation must be performed only after
the model-selection procedure has been completed and
the selected configurations have been frozen.

The test-set lock is a procedural safeguard and
does not replace experimental discipline.

## Automated Testing

Run the complete automated test suite:

```powershell
python -m pytest tests/ -v
```

For a shorter test summary:

```powershell
python -m pytest tests/ -q
```

Run individual test modules:

```powershell
python -m pytest tests/test_data.py -v
python -m pytest tests/test_splits.py -v
python -m pytest tests/test_preprocessing.py -v
python -m pytest tests/test_metrics.py -v
python -m pytest tests/test_tuning.py -v
python -m pytest tests/test_input_validation.py -v
```

### Verified Foundation Test Results

| Test Module | Passing Tests |
|---|---:|
| Configuration, loading and cleaning | 17 |
| Dataset splitting and leakage protection | 17 |
| Feature schema and preprocessing | 37 |
| Evaluation metrics | 21 |
| Hyperparameter search and experiment logging | 55 |
| Input validation | 42 |
| Total | 189 |

The shared foundation has successfully passed all
189 automated tests locally (revision `15ce2cd`). The PR #4 follow-up adds five test cases for task-aware hashes and candidate-score consistency; run the suite to verify the expected total of 194.

Foundation tests use synthetic datasets, temporary
files and controlled fixtures. The original H2
dataset is not required to execute these tests.

## Local Verification

The foundation previously passed automated checks on Windows and Ubuntu.
GitHub Actions is disabled at repository level; the workflow, CODEOWNERS
and PR template are removed in the updated foundation. Run the local test
suite before submitting changes for independent peer review:

```powershell
python -m pytest tests/ -q
```

## Implementation Contract

All members must follow the corrected CSE382 Project
Handbook and the agreed shared interfaces.

Shared interface documentation is maintained in
`docs/interfaces.md`.

Changes to shared interfaces must be coordinated with
the affected module owners before integration.

## Git Collaboration Workflow

The repository uses the following branch structure:

| Branch | Responsibility |
|---|---|
| `main` | Stable integrated project |
| `develop` | Team integration |
| `adel/foundation` | Shared foundation |
| `mokhtar/regression` | Regression |
| `fawzy/classification` | Classification |
| `omar/clustering` | Clustering |
| `mohammed/evaluation-pca-lda` | Evaluation and dimensionality reduction |
| `hala/eda-app` | EDA and application |

All members should:

1. Develop on their assigned personal branch.
2. Synchronize regularly with develop.
3. Create meaningful incremental commits.
4. Run relevant automated tests.
5. Open a pull request targeting develop.
6. Obtain approval from another teammate.
7. Confirm local tests pass before merging.
8. Preserve individual commit history using merge commits.

### Starting or resuming a personal branch

First inspect `git status`, `git branch -vv` and `git remote -v`. Preserve
existing work with local commits and a backup before synchronization. If
`origin` points to a bundle or a replacement repository, verify the shared
history before changing it to the original repository URL:

```powershell
git remote set-url origin https://github.com/ahmedadell-x11/CSE382-City-Hotel-Booking.git
git fetch origin
```

If no origin exists, use `git remote add origin <original-url>` instead.
If the existing history is unrelated or branches diverge unexpectedly, stop
and coordinate recovery; do not force-push or overwrite existing work.

New members should check `git branch -a` after fetching. If their assigned
branch already exists remotely, use `git switch --track origin/<personal-branch>`;
otherwise create it with `git switch -c <personal-branch> origin/develop`.
Replace placeholders with the assigned branch name. Existing members should
stay on their own branch and merge its remote counterpart if it exists,
then merge `origin/develop`. Resolve conflicts before proceeding.

```powershell
git fetch origin
git merge origin/develop
.\.venv\Scripts\python.exe -m pytest tests/ -q
git push -u origin HEAD
```

The example assumes the current branch is your personal branch, its remote
work has already been reconciled, and all local tests pass. Never push
directly to `main` or `develop`. Open a PR targeting `develop`. Both shared
branches retain one independent approval, approval of the latest reviewable
push and conversation resolution; remote CI checks are not required.

Module ownership and independent manual reviewers follow the corrected
team handbook. Share actual test results and the tested commit SHA with
the reviewer. Use merge commits to preserve individual history. Google Drive
and verified Git bundles remain backups and report-sharing resources, not
the primary code collaboration mechanism. Members without restored access
can continue offline and coordinate integration of their genuine commits.

## Repository Hygiene

The following files must not be committed:

- Raw datasets.
- Python virtual environments.
- Python cache files.
- Trained models and fitted pipeline artifacts.
- Passwords, authentication tokens or other secrets.

Trained model and preprocessing artifacts must be
generated locally and made available for the final
application demonstration.

The submitted ZIP must exclude trained models and
serialized fitted pipelines.

## Integration Status

The shared foundation and reusable utilities have
been implemented and tested.

The foundation quality-assurance work includes:

- Canonical dataset partitioning.
- Shared preprocessing.
- Standardized evaluation metrics.
- Hyperparameter search utilities.
- Deterministic experiment logging.
- Booking input validation.
- Automated foundation tests.

Task-specific model experiments, final model selection,
application commands and final experimental results
will be documented and verified after team integration.

## Final Submission

The final README will include:

- Exact commands for reproducing model experiments.
- Exact commands for generating trained artifacts.
- Application execution and inference commands.
- Locations of evaluation results and figures.
- The submitted Git revision.
- Final project integration status.


## Regression Inference and Reproducibility

The selected ADR prediction model is a tuned Random Forest,
trained on the canonical training and validation partitions.

Official held-out test results:
- MAE: 10.56
- RMSE: 18.29
- R2: 0.8142

To predict ADR for a sample booking:

    python -m scripts.predict_adr --input examples/adr_booking_example.json

The saved pipeline is expected at
`artifacts/regression/final_pipeline.joblib`.

For reproducibility, input validation, model reconstruction,
and testing instructions, see
[Regression Reproducibility](docs/regression_reproducibility.md).

The trained model is stored locally and excluded from Git.
