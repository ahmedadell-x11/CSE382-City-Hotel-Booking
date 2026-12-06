# CSE382 — City Hotel Booking Demand

## Project Overview

An end-to-end machine learning system developed for CSE382 — Introduction to Machine Learning.

The project uses the City Hotel (H2) booking demand dataset to implement:

- Regression: Average Daily Rate (ADR) prediction.
- Classification: Booking cancellation prediction (IsCanceled).
- Clustering: Discovery of booking and customer segments.
- Dimensionality reduction using PCA and LDA.
- Hyperparameter optimization and model comparison.
- Saved machine learning pipelines and command-line inference.

## Team Members

| Name | Responsibility | Development Branch |
|---|---|---|
| Ahmed Adel Galal | Project Foundation & Data Pipelines | `adel/foundation` |
| Ahmed Mokhtar Zahed | Regression | `mokhtar/regression` |
| Ahmed Medhat Fawzy | Classification | `fawzy/classification` |
| Omar Medhat Hamdy | Clustering | `omar/clustering` |
| Mohammed Hassan Mohammed | PCA/LDA, Evaluation & Experimental Integrity | `mohammed/evaluation-pca-lda` |
| Hala Mostafa ElTaweel | EDA, Application & Integration | `hala/eda-app` |

## Repository Structure

| Directory | Purpose |
|---|---|
| `config/` | Task-specific configurations |
| `data/` | Raw dataset and saved split indices |
| `src/` | Modular Python implementation |
| `artifacts/` | Locally generated trained pipelines and models |
| `outputs/` | Evaluation results, figures and experiment tables |
| `examples/` | Example booking inputs |
| `tests/` | Automated software tests |
| `docs/` | Shared interfaces, leakage audits and technical documentation |
| `reports/` | Milestone progress report and final report |

## Dataset

Hotel Booking Demand — City Hotel (H2).

- Original records: 79,330.
- Source variables: 31.
- Regression target: `ADR`.
- Classification target: `IsCanceled`.
- Clustering: Unsupervised.

Exact duplicate source records are removed before splitting. Actual retained and removed row counts will be recorded after data preparation.

Dataset source:

https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv

Original publication:

https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/

## Environment

- Python 3.12
- Git and GitHub
- Fixed random seed: 42

Dependency installation and reproduction commands will be completed as the corresponding modules are implemented and verified.

## Git Workflow

- `main`: Stable project version.
- `develop`: Integration branch.
- Personal branches: Individual module development.

Changes are merged into `develop` through reviewed pull requests.

## Implementation Contract

All members must follow the corrected CSE382 Project Handbook and the shared interfaces documented in `docs/interfaces.md`.

## Repository

https://github.com/ahmedadell-x11/CSE382-City-Hotel-Booking

## Project Status

Under development.
