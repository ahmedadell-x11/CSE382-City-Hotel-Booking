# Regression Integration Handoff

## Branch
Regression branch: mokhtar/regression
Shared application branch: hala/eda-app

## Prediction Interface

Import:
    from src.regression.inference import predict_adr

Usage:
    predicted_adr = predict_adr(booking)

The function accepts one booking dictionary or a list of bookings.
Each booking must contain the 18 required supervised features.

Input validation is handled by:
    src.app.input_validation.validate_booking

Example input:
    examples/adr_booking_example.json

Verified example prediction: ADR 119.53.

## Saved Model

Required local artifact:
    artifacts/regression/final_pipeline.joblib

The trained model is approximately 580 MB and excluded from Git.

Reproduction instructions:
    docs/regression_reproducibility.md

## Application Integration

Hala's application already supports the command structure:
    predict --task regression --input

The application owner needs to connect this command to the
regression prediction interface.

Integration must:
- Load booking JSON.
- Validate booking inputs.
- Predict ADR without retraining.
- Handle missing model artifacts and invalid inputs.
- Display predictions clearly.

## Regression Report

Report section:
    docs/regression_report_section.md

Official final-test results:
- MAE: 10.5619
- MSE: 334.6223
- RMSE: 18.2927
- R2: 0.8142

The held-out test was evaluated once and must not be repeated.

## Integration Verification

Last verified full suite:
752 passed, 5 skipped.

Comparison with origin/develop:
No overlapping modified file paths were detected.

Post-merge verification commands:
    python -m pytest -q --disable-warnings
    python -m scripts.predict_adr --input examples/adr_booking_example.json

The shared application's prediction command requires a
separate integration smoke test.

## Remaining Dependencies

- Team-approved merge into develop.
- Shared CLI integration by the application owner.
- Availability of the trained model for demonstration.
- Integration into the final team report.
- Final submission verification.


## Handbook v1.1 artifact contract

The application-facing regression artifact is:

- `artifacts/regression/best_pipeline.joblib`
- `artifacts/regression/metadata.json`

The original `final_pipeline.joblib` is retained locally as the
historical fitted artifact. The exported model is a byte-identical
copy, not a new training run.

To export from the existing local fitted artifact:

    python -m scripts.export_regression_contract

The exporter verifies the frozen regression evidence and official
test record before publishing the new artifact and metadata.
It refuses to overwrite existing contract files.

The metadata contains the ordered feature schema, selected model,
hyperparameters, validation/test metrics, split hash, library versions,
source provenance and SHA-256 of the exported artifact.

The training_commit field currently identifies commit a84ec9a,
which recorded the final evaluation evidence. The exact training
execution commit was not independently captured. Confirm this
provenance convention with the integration reviewer.

Both `.joblib` files remain local and must not be committed or
included in the submission ZIP. The small metadata JSON can be
versioned. Regenerate the fitted pipeline using the documented
reproducibility procedure when no local artifact exists.

Hala owns connecting the shared application loader and verifying
artifact hash, package versions and schema before inference.


## Finalization-to-export regeneration sequence

The regression finalization function retains its original output contract:
`artifacts/regression/final_pipeline.joblib`.

After authorized finalization, the handbook exporter reads that artifact
and creates `artifacts/regression/best_pipeline.joblib` plus `metadata.json`:

    python -m scripts.export_regression_contract

The exporter verifies frozen selection and evidence, uses the existing
official evaluation record, checks artifact hashes, and never retrains
or repeats held-out test evaluation.

The exporter refuses to overwrite existing files. For a clean
regeneration, all prerequisites must be present and finalization must
be explicitly authorized under the original frozen protocol.

For the existing project, reuse the already trained and verified local
artifacts. Do not rerun finalization or final-test evaluation.
