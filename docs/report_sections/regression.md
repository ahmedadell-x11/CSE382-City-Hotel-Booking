
# Regression Component — Milestone 1

- **Author:** Ahmed Mokhtar Zahed
- **Project:** CSE382 — City Hotel Booking Demand
- **Development branch:** `mokhtar/regression`
- **Original verified implementation revision:** `3e802f8`
- **Synchronized implementation revision:** `d74d083`
- **Post-review verified implementation revision:** `d356ab2`
- **Independent review:** Pull Request #5; final approval pending

## 1. Regression Objective and Prediction Point

The regression task predicts the Average Daily Rate (ADR) associated with a City Hotel booking using the H2 dataset. ADR is the continuous response variable; the inputs are 18 approved booking-related features. H1 (Resort Hotel) is excluded from all experiments.

The assumed prediction point is booking creation. The model therefore uses information plausibly available when the reservation is entered, rather than information resulting from its subsequent lifecycle. The released dataset consists of retrospective booking records, not verified booking-time snapshots. Consequently, the approved features are treated as proxies for initial booking information, and their original availability cannot be guaranteed for every observation. The results measure predictive association under this assumption, not a causal pricing policy or a verified prospective deployment.

## 2. Preliminary Feature Leakage Audit

The preliminary audit covers all 31 original source fields: 18 approved predictors, 12 excluded fields and one target. The internal `row_id` is also excluded from the model inputs and is used only for record alignment and partition integrity.

| Feature type | Approved fields |
|---|---|
| Numerical (11) | `LeadTime`, `ArrivalDateYear`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `PreviousCancellations`, `PreviousBookingsNotCanceled` |
| Categorical (7) | `ArrivalDateMonth`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `IsRepeatedGuest`, `ReservedRoomType` |

| Excluded fields | Main reason for exclusion |
|---|---|
| `IsCanceled`, `AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`, `ReservationStatus`, `ReservationStatusDate` | Later booking outcomes or operational information; temporal leakage risk. |
| `DepositType`, `CustomerType`, `RequiredCarParkingSpaces`, `TotalOfSpecialRequests` | Availability at booking creation is uncertain. |
| `Agent`, `Company` | Identifier memorization, high cardinality and uncertain availability. |
| `ADR` | Regression target; direct target leakage if used as a predictor. |

The historical variables must refer to events preceding the current booking. Planned stay dates, durations and guest counts are assumed to reflect initial reservation information. The reserved room type is used instead of the eventual assigned room type.

The full field-level audit, including availability, role, decision, risk and justification, is maintained in [`docs/leakage/regression.csv`](../leakage/regression.csv). The configured schema matches this audit.

The audit is implemented and locally verified. Mohammed Hassan's independent implementation and preliminary leakage-integrity review of Pull Request #5 at revision `d74d083` confirmed consistency between the complete 31-column leakage audit and the approved 18-feature regression schema. No current data leakage was identified in the reviewed implementation. Final pull request approval remains pending independent execution of the corrected test suite.

## 3. Data Preparation and Evaluation Protocol

The regression component reuses the shared H2 loading, cleaning, splitting and preprocessing utilities. H2 contains 79,330 original records and 31 source fields. The shared cleaning policy removes 25,902 exact duplicate rows, retaining 53,428 records with stable row identifiers. Invalid values in nonnegative count fields are converted to missing values; finite ADR targets are retained, including unusual values.

| Partition | Records | Role |
|---|---:|---|
| Training | 37,399 | Model fitting and five-fold cross-validation |
| Validation | 8,014 | Independent development evaluation |
| Final test | 8,015 | Reserved for authorized final evaluation in M2 |
| Total | 53,428 | Cleaned dataset |

The canonical partitions use a stratified random 70/15/15 split based on `IsCanceled`, with random seed 42. Although `IsCanceled` is used for stratification, it is not a regression predictor. The five predefined CV folds are reused in their saved order; each held-out fold is evaluated by a model fitted on the other four folds. The final test partition remains locked throughout M1.

The preprocessing pipeline is implemented as a scikit-learn `ColumnTransformer` followed by the Ridge estimator. Numerical features use median imputation and standardization. Categorical features use constant imputation (`__MISSING__`) and one-hot encoding, with rare-category minimum frequency 10 and unknown categories ignored. The original-feature representation uses sparse-enabled preprocessing. Data-dependent transformations are fitted only on the corresponding training data, independently within each CV fold; the validation partition is transformed without refitting.

## 4. Initial Ridge Baseline

Ridge Regression is a linear regression model with an L2 penalty on the feature coefficients. Regularization discourages excessively large coefficients and is useful when numerical and one-hot encoded predictors are correlated. Numerical scaling is important because the penalty depends on coefficient magnitude.

| Setting | Value |
|---|---|
| Model | `sklearn.linear_model.Ridge` |
| Configuration | Untuned baseline |
| Alpha | 1.0 |
| Fit intercept | True |
| Solver | `auto` |
| Tolerance | 0.0001 |
| Representation | Original (no PCA) |
| CV workers | 2 |
| Primary selection metric | MAE |

The model is configured in `config/regression.yaml` and constructed in `src/regression/models.py`. The training, evaluation, baseline execution and diagnostics modules reuse the shared preprocessing and metric interfaces. No regression hyperparameter search has been performed in M1.

## 5. Experimental Results

MAE measures average absolute prediction error. MSE averages squared errors, RMSE expresses the square-error metric in ADR units, and R² measures explained variation relative to a constant-mean reference. MAE is the agreed primary selection criterion because it is less sensitive to extreme residuals than squared-error metrics.

| Metric | Training | Five-fold CV mean | Validation |
|---|---:|---:|---:|
| MAE | 17.2659 | 17.3306 | 17.0351 |
| MSE | 1360.9320 | 1366.7573 | 588.2342 |
| RMSE | 36.8908 | 33.0624 | 24.2535 |
| R² | 0.4641 | 0.5680 | 0.6634 |

The reference full-training pipeline fit took 0.3502 seconds. The sum of five CV fold fit durations was 1.7665 seconds; this is not parallel wall-clock time. Training and validation metrics come from the same fitted pipeline. The CV metrics are arithmetic means of individual fold metrics, so mean CV RMSE need not equal the square root of mean CV MSE.

The validation MAE of 17.0351 ADR units provides the initial benchmark for M2. Validation R² of 0.6634 indicates that the model explains approximately 66.34% of the validation target variation relative to the mean-reference model. Training and validation MAE are similar, but their RMSE values differ substantially. The residual investigation below explains why this difference should not be interpreted as straightforward evidence of overfitting or underfitting.

Official CV and validation records are saved in [`results.csv`](../../outputs/regression/results.csv); training metrics are stored separately in [`training_diagnostics.json`](../../outputs/regression/training_diagnostics.json). No final test results are reported.

## 6. Diagnostic Figures and Interpretation

### 6.1 Actual versus Predicted ADR

![Ridge baseline actual versus predicted validation ADR](../../outputs/regression/actual_vs_predicted.png)

*Figure R1. Actual versus predicted ADR for the 8,014 validation observations. The dashed diagonal represents perfect predictions.*

The predictions exhibit a positive relationship with actual ADR but show substantial dispersion. Several high-rate bookings are underpredicted, while some low-rate and zero-rate bookings are overpredicted. These patterns reveal limitations of the linear baseline in representing extreme target values.

### 6.2 Validation Residuals

![Ridge baseline validation residuals](../../outputs/regression/residuals.png)

*Figure R2. Validation residuals (actual ADR minus predicted ADR) against predicted ADR.*

The mean validation residual is -0.0464 ADR units, indicating little average signed bias, although individual errors can be large. The descending diagonal associated with zero-ADR bookings follows the relationship residual = -prediction. The scatter also suggests nonuniform error spread; formal statistical testing would be needed to establish heteroscedasticity.

### 6.3 Residual Distribution

![Training and validation residual distributions](../../outputs/regression/residual_distribution.png)

*Figure R3. Full-range and central 1st–99th percentile residual distributions.*

The central distributions overlap substantially. The 99th percentile absolute residual is 88.7038 in training and 88.9774 in validation, despite the different RMSE values. The full-range plot reveals the much larger training residual tail. The zoomed panel is used only for visual interpretation; no observations are removed from the experiment.

### 6.4 ADR Target Distribution and Extreme Observation

![Training and validation ADR distributions](../../outputs/regression/adr_distribution.png)

*Figure R4. Training and validation ADR distributions, showing the full range and central percentile range.*

| Diagnostic | Training | Validation |
|---|---:|---:|
| Median actual ADR | 105.30 | 105.00 |
| 99th percentile actual ADR | 235.00 | 237.17 |
| Maximum actual ADR | 5400.00 | 451.50 |
| Maximum absolute residual | 5330.59 | 293.79 |
| Largest approximately 1% of residuals: share of squared error | 65.80% | 23.61% |

The central ADR distributions are similar, but the training partition contains an extreme recorded ADR of 5400. The full-training Ridge model predicts 69.4086 for this observation, producing a residual of 5330.5914. Its squared residual alone accounts for approximately 55.83% of total training squared error, calculated as the squared residual divided by the product of training MSE and sample count. The largest 374 training absolute residuals account for 65.80% of the training squared-error sum.

This observation is retained under the approved cleaning policy. Its authenticity as a genuine booking rate or a recording anomaly has not been established. Removing it merely to improve RMSE would compromise the comparability of experiments.

### 6.5 Canonical CV Fold Comparison

![Individual canonical CV fold errors](../../outputs/regression/cv_fold_metrics.png)

*Figure R5. MAE and RMSE across the five saved CV folds.*

| Fold | MAE | RMSE | R² |
|---:|---:|---:|---:|
| 0 | 17.1169 | 24.8462 | 0.6613 |
| 1 | 17.2780 | 25.1061 | 0.6508 |
| 2 | 17.3514 | 24.6003 | 0.6686 |
| 3 | 17.1597 | 24.6153 | 0.6625 |
| 4 | 17.7467 | 66.1442 | 0.1970 |

Fold 4 contains the extreme ADR observation. Its held-out prediction is 66.0358, producing a residual of 5333.9642. This single residual contributes approximately 86.95% of fold 4 squared error; the largest 75 absolute residuals contribute 89.58%. The other four folds have RMSE values near 25, while fold 4 has an RMSE of 66.1442. MAE remains comparatively stable, illustrating its lower sensitivity to extreme residuals.

All five folds remain included in official evaluation. Detailed numerical evidence is stored in [`residual_diagnostics.json`](../../outputs/regression/residual_diagnostics.json).

## 7. Limitations and Software Verification

The unconstrained Ridge model produces 194 negative predictions in training (0.52%) and 50 in validation (0.62%). Such estimates may be unsuitable for a practical pricing application. Predictions were not clipped or otherwise modified for evaluation. Additional limitations include retrospective feature availability, sensitivity to unusual targets and the restricted expressiveness of a linear model. The random split does not establish performance on a future chronological booking cohort.

The original 34 regression-specific Pytest cases use synthetic canonical partitions and temporary output directories to verify model construction, parameter validation, training-only preprocessing, CV alignment, independent metric calculations, evaluation without refitting, test-lock enforcement, persistence, overwrite protection and figure generation.

At the original implementation checkpoint `3e802f8`, all 34 tests passed; the complete local suite of 206 tests (172 foundation and 34 regression) also passed on Python 3.12.10 with scikit-learn 1.5.2. The full run took 11.51 seconds and reported 15 nonblocking third-party warnings. Tests did not modify the official regression outputs.

A small discrepancy was observed between sequential and two-worker CV during diagnostic development. The diagnostic implementation was corrected to use the same configured CV execution protocol as the official baseline and reuse the fitted fold estimators. The corrected diagnostic metrics matched the official baseline at full recorded precision in the verified run. The precise underlying numerical mechanism was not established. Permanent integration tests cover both worker configurations.

These checks establish software behavior under the tested conditions, not guaranteed predictive accuracy on future bookings.

### 7.1 Post-Foundation Synchronization

Following the restoration of GitHub collaboration, the regression branch was synchronized with shared foundation revision `790aa85` through merge commit `729b279`.

The strengthened shared experiment logger introduced stricter validation of canonical split identities. The regression test fixtures were updated to use isolated synthetic split manifests consistent with the synthetic experiment records. This compatibility correction was committed as `d74d083`.

The existing Ridge experimental records were checked against the canonical split identity and updated logger requirements without retraining the official model or modifying the saved results.

The complete project test suite passed with 228 tests, including all 34 regression-specific tests. The regression suite completed in 7.17 seconds and the complete suite in 9.70 seconds.

The implementation was subsequently published through [Pull Request #5](https://github.com/ahmedadell-x11/CSE382-City-Hotel-Booking/pull/5), targeting the shared `develop` branch.

### 7.2 Independent Implementation Review

Mohammed Hassan conducted an independent implementation, experimental evidence and preliminary leakage-integrity review of revision `d74d083`.

The review verified:

- Consistency between the complete leakage audit and the approved regression feature schema.
- Correct exclusion of the target and leakage-prone variables.
- Configuration-driven Ridge model construction.
- Training-only preprocessing and canonical five-fold cross-validation.
- Feature-target alignment and evaluation without refitting.
- Consistent canonical split identity.
- Independent recalculation of all four recorded CV mean metrics.
- Consistency between experimental and diagnostic results.
- Appropriate interpretation and retention of the extreme ADR observation.
- Separation of training diagnostics from official evaluation records.
- Final-test protection and meaningful automated test coverage.

The reviewer identified no current data leakage or numerical inconsistencies in the reviewed experimental evidence.

Two findings were raised:

| Finding | Severity | Local resolution |
|---|---|---|
| R1: Frozen validation result protection | Medium | Added a baseline execution guard and four automated test cases. |
| R2: Documentation synchronization | Low | Supplemented the historical report with synchronized implementation and verification evidence. |

Both corrections preserve the original experimental methodology and results.

### 7.3 Frozen Selection Protection

The baseline runner now checks for `selection.json` in the configured regression output directory before loading canonical splits, constructing the model pipeline, performing cross-validation, training or modifying experimental outputs.

The presence of this file is conservatively treated as a frozen selection marker. Baseline execution raises `PermissionError` when the marker exists, including when its contents are empty or malformed.

This protection complements the existing final-test lock and protection against overwriting unrelated experiment records.

The four additional automated test cases cover:

- Frozen selection before final-test evaluation.
- Frozen selection after final-test evaluation.
- Malformed selection metadata.
- Empty selection metadata.

Each case verifies that data loading, model construction, training, evaluation and result writing are prevented. Existing files and directories are checked for preservation, including byte-for-byte comparison of file contents. Configuration immutability is also verified.

The correction was committed as `d356ab2`.

The existence-based guard protects sequential baseline execution. Its compatibility with the final M2 selection infrastructure must be confirmed during integration; it is not a concurrent file-locking mechanism.

### 7.4 Verification History

| Checkpoint | Revision | Regression tests passed | Complete suite passed | Full suite duration |
|---|---|---:|---:|---:|
| Original M1 implementation | `3e802f8` | 34 | 206 | 11.51 s |
| Post-foundation synchronization | `d74d083` | 34 | 228 | 9.70 s |
| Post-review freeze correction | `d356ab2` | 38 | 232 | 11.17 s |

The post-review targeted verification passed all nine selected tests in 2.58 seconds. The complete regression suite passed all 38 tests in 7.26 seconds, and the complete project suite passed all 232 tests in 11.17 seconds.

All verification used Python 3.12.10 and the pinned project dependencies, including scikit-learn 1.5.2. The Python patch version differs from the exact Python 3.12.0 version specified in the shared environment documentation.

The complete post-review suite reported 15 nonblocking third-party warnings: Matplotlib/Pyparsing deprecation warnings and a Joblib physical CPU-core detection warning on Windows.

Git diff inspection confirmed that the freeze-protection correction modified only the regression baseline runner and regression-specific test file. All original regression tests were preserved. The official regression experimental outputs and shared configuration remained unchanged.

The original Ridge metrics, training times, diagnostic figures and canonical split identity therefore remain the reference M1 experimental evidence.

The final test partition remains locked and unused for model selection. Local implementation correction verification is complete; independent retesting, final pull request approval and authorized integration remain pending.

## 8. Reproducibility and Individual Contributions

From the repository root, with the specified dependencies, H2 data and canonical splits available, the completed regression experiments and tests can be reproduced using:

```powershell
python -m src.regression.baseline
python -m src.regression.visualize
python -m pytest tests/test_regression.py -v
python -m pytest tests/ -q
```

The experiment commands regenerate their respective outputs; fitting times can vary across runs. The committed reference results should be preserved for reporting. The automated tests use temporary output paths.

Baseline reproduction is permitted only during the authorized development stage, while the final test partition remains locked and no regression selection marker exists. After model selection has been frozen, the baseline runner rejects execution to preserve the experimental evidence used for selection.

The selection marker must not be removed merely to bypass this protection. Diagnostic regeneration should likewise be avoided after selection freeze unless explicitly authorized through the agreed reproducibility procedure.

For software verification without regenerating official experimental outputs, execute:

```powershell
python -m pip check
python -m pytest tests/test_regression.py -q
python -m pytest tests/ -q
```

The freeze-protection functionality can be verified independently using:

```powershell
python -m pytest tests/test_regression.py -q -k "baseline_refuses_frozen_selection"
```

The expected result at revision `d356ab2` is four passing freeze-protection test cases.

Canonical split SHA-256:

`48c94477bf56ce246d372cf80f73ec4f911017e6b7eed12bd24c53d8a1539fcd`

### Individual Contributions

| Commit | Individual contribution |
|---|---|
| `5d95896` | Regression objective and booking-time assumptions |
| `c7778ba` | Complete preliminary feature leakage audit |
| `85dd8b5` | Regression configuration and search spaces |
| `65f4457` | Configuration-driven Ridge constructor |
| `c74e2b6` | Leakage-safe training pipeline |
| `b5e1a7f` | Canonical CV and evaluation |
| `07e1db5` | Reproducible baseline and saved results |
| `2a53765` | Residual diagnostics and evaluation figures |
| `3e802f8` | Regression-specific automated tests |
| `82e37cf` | M1 regression report and experimental interpretation |
| `d74d083` | Synthetic split-manifest isolation for strengthened logger compatibility |
| `d356ab2` | Frozen selection protection and four additional automated test cases |

The regression component also contributed a review of the shared metrics, tuning and logging interfaces, accepted by the foundation owner.

The implementation was synchronized with the updated shared foundation through merge commit `729b279` and published through Pull Request #5.

The independent regression review confirmed the functional and preliminary leakage-control objectives. The requested freeze protection and documentation synchronization corrections are included in the local implementation and this report. Independent retesting, final approval and authorized integration remain outstanding.

## 9. Remaining Milestone 2 Work

M2 will extend the regression comparison to Ridge, Decision Tree and Random Forest, each in untuned and hyperparameter-tuned configurations. The approved search spaces are already defined in `config/regression.yaml`; the additional model constructors and tuning experiments remain to be implemented.

Model comparisons will use the same canonical partitions and primary MAE criterion, with an original-feature versus PCA comparison coordinated with the dimensionality-reduction owner.

The selection decision must be frozen before authorized final-test evaluation. The baseline execution guard introduced during M1 review provides preliminary protection for frozen regression evidence. All subsequent training, tuning, comparison and final-evaluation workflows must remain consistent with the agreed shared selection and test-lock contracts.

The selected pipeline and metadata will be saved locally for inference and integrated into the final CLI, with further tests, documented reproducibility and final report results.

The final test partition remains locked at the M1 checkpoint.

## References

- CSE382 End-to-End Machine Learning Project Requirements, Section 7 (Task A — Regression) and Milestone 1 requirements.
- CSE382 Team Project Handbook, corrected version 1.1, Sections 5.2, 5.8, 6.2 and 9.1.
- Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/
