# Supplementary Clustering Investigation

> Historical investigation record: this section preserves the supplementary
> evidence produced before the final methodology decision. The approved adjusted
> preprocessing and Ward-Euclidean selection are documented in `clustering.md`.



Author: Omar Medhat Hamdy

Status: Supplementary methodology proposal pending team approval.

## 1. Objective

Investigate the failure of the original Agglomerative
Clustering search without relaxing the minimum cluster-size
constraint or removing input features and observations.

The investigation also evaluates whether an adjusted
preprocessing representation can be applied consistently
to K-Means, Gaussian Mixture Models and Agglomerative Clustering.

## 2. Experimental Controls

All reference comparisons retain:

- The original 5,000-booking common sample.
- The original 14 booking-time input features.
- Random seed 42.
- The original hyperparameter search spaces.
- The minimum cluster fraction of 1%.
- Euclidean Silhouette and Davies-Bouldin evaluation.
- Exclusion of supervised targets and post-booking information.

The original experimental records and fitted artifacts
remain unchanged.

## 3. Original Hierarchical Search Limitation

The original Agglomerative search contained 42 configurations.

Of these:

- 35 were compatible and evaluated.
- 7 were incompatible Ward-Manhattan combinations.
- No configuration satisfied the minimum cluster-size constraint.

A supplementary cosine-distance search identified seven
acceptable configurations. Its selected configuration used
complete linkage, cosine distance and three clusters.

However, its Euclidean Silhouette was only 0.061232.

## 4. Preprocessing Investigation

Inspection of the original transformed representation
revealed that standardization disproportionately amplified
rare booking-history and baby-count features.

Maximum absolute standardized values included:

- PreviousBookingsNotCanceled: 34.194.
- PreviousCancellations: 29.652.
- Babies: 12.268.

The adjusted representation replaces three standardized
numeric columns as follows:

| Feature | Adjusted transformation |
|---|---|
| PreviousBookingsNotCanceled | log1p of median-imputed count |
| PreviousCancellations | log1p of median-imputed count |
| Babies | Median-imputed count without standardization |

All remaining transformed features are unchanged.

The transformations reduce the influence of extreme counts
while preserving valid zero values, observations and features.

No outlier removal or minimum cluster-size relaxation
was performed.

## 5. Adjusted Hierarchical Optimization

The complete original hierarchical search was repeated.

| Outcome | Configurations |
|---|---:|
| Accepted | 8 |
| Rejected | 27 |
| Incompatible | 7 |
| Total | 42 |

The highest-Silhouette accepted configuration was:

- Complete linkage.
- Manhattan distance.
- Two clusters.

Its reference results were:

| Metric | Value |
|---|---:|
| Adjusted Euclidean Silhouette | 0.314362 |
| Original-space Euclidean Silhouette | 0.310948 |
| Adjusted Davies-Bouldin | 1.432508 |
| Manhattan Silhouette | 0.263541 |
| Cluster sizes | 122 / 4878 |

The clusters primarily distinguished extended-stay bookings
from regular-stay bookings.

The significant imbalance motivated further stability analysis.

## 6. Stability Investigation

Three hierarchical candidates were evaluated:

- Adjusted Complete-Manhattan, two clusters.
- Adjusted Ward-Euclidean, two clusters.
- Original Complete-Cosine, three clusters.

Each candidate was evaluated on:

- The reference sample of 5,000 bookings.
- Five additional random samples of 5,000 bookings.
- Five reference subsamples of 4,000 bookings.

Additional seeds were 43 through 47.

The preprocessing pipeline was refitted for each sample.
Hyperparameters remained fixed.

This produced 33 model fits.

Partition agreement was evaluated using Adjusted Rand Index
and matched cluster-level Jaccard similarity on overlapping
booking IDs.

### 6.1 Stability Results

| Candidate | Accepted additional samples | Accepted subsamples | Mean additional-sample ARI | Mean subsample ARI |
|---|---:|---:|---:|---:|
| Complete-Manhattan | 0/5 | 2/5 | 0.2165 | 0.5059 |
| Ward-Euclidean | 5/5 | 5/5 | 0.9651 | 0.9663 |
| Complete-Cosine | 5/5 | 5/5 | 0.2036 | 0.1947 |

The Complete-Manhattan additional-sample ARI average
includes only two defined comparisons. Three comparisons
were excluded because the overlapping partitions lacked
sufficient cluster diversity under the diagnostic protocol.

The Ward-Euclidean configuration maintained a minimum
cluster fraction of at least 8.76% across the additional runs.

Its mean cluster-level Jaccard similarities were:

| Cluster | Additional samples | Reference subsamples |
|---|---:|---:|
| Majority | 0.9943 | 0.9948 |
| Minority | 0.9499 | 0.9503 |

These results support Ward-Euclidean as the strongest
stability-supported candidate among the three tested
hierarchical configurations.

## 7. Ward Cluster Interpretation

| Characteristic | Cluster 0 | Cluster 1 |
|---|---:|---:|
| Bookings | 4549 | 451 |
| Percentage | 90.98% | 9.02% |
| Mean adults | 1.872 | 1.905 |
| Mean children | 0.011 | 1.461 |
| Mean lead time | 76.360 | 81.541 |
| Mean stay duration | 3.160 | 2.969 |

The clusters primarily distinguish bookings with few or
no children from predominantly family bookings.

This distinction persisted across the five additional
random samples.

The interpretation is descriptive rather than causal.
The dominant contribution of the Children feature should
be acknowledged when interpreting the segmentation.

## 8. Consistent Three-Algorithm Comparison

All three algorithms were evaluated using the same adjusted
representation and unchanged hyperparameter search spaces.

| Algorithm | Configurations | Original accepted | Adjusted accepted |
|---|---:|---:|---:|
| K-Means | 28 | 4 | 28 |
| GMM | 28 | 12 | 20 |
| Agglomerative | 42 | 0 | 8 |
| Total | 98 | 16 | 56 |

All 91 compatible adjusted configurations were evaluated.

### 8.1 Selected Configurations

| Algorithm | Parameters |
|---|---|
| K-Means | 5 clusters, random initialization, n_init=10 |
| GMM | 2 components, tied covariance, reg_covar=0.0001 |
| Agglomerative Silhouette winner | Complete, Manhattan, 2 clusters |
| Agglomerative stability candidate | Ward, Euclidean, 2 clusters |

### 8.2 Adjusted-Space Evaluation

| Configuration | Silhouette | Davies-Bouldin |
|---|---:|---:|
| K-Means tuned | 0.151553 | 1.786379 |
| GMM tuned | 0.164504 | 2.224913 |
| Complete-Manhattan | 0.314362 | 1.432508 |
| Ward-Euclidean | 0.257207 | 1.566136 |

### 8.3 Common Original-Space Evaluation

| Configuration | Original model Silhouette | Adjusted model Silhouette |
|---|---:|---:|
| K-Means tuned | 0.113933 | 0.140594 |
| GMM tuned | 0.254095 | 0.177284 |

Adjusted preprocessing improved K-Means separation and
substantially increased acceptable configurations.

GMM exhibited a trade-off: lower Silhouette but improved
Davies-Bouldin and greater search-space feasibility.

Adjusted preprocessing is therefore not universally superior.

## 9. K-Means Booking Segments

The adjusted five-cluster K-Means configuration identified:

| Cluster | Bookings | Main interpretation |
|---|---:|---|
| 0 | 589 | Extended stays |
| 1 | 445 | Family bookings |
| 2 | 2345 | Predominantly two-adult shorter stays |
| 3 | 766 | Advance bookings |
| 4 | 855 | Predominantly solo, short-notice bookings |

These profiles suggest potentially useful hotel management
segments, although their stability has not yet been assessed.

## 10. Proposed Methodology

Subject to independent review and team approval:

- Adopt adjusted preprocessing consistently across all
  three clustering algorithms.
- Retain the original feature set and search grids.
- Retain the 1% minimum cluster-size constraint.
- Preserve the original experiment records.
- Consider Ward-Euclidean for hierarchical clustering
  because of its demonstrated stability.
- Preserve Complete-Manhattan as the reference-sample
  Silhouette winner rather than concealing its results.

Selecting Ward instead of Complete-Manhattan would require
an explicitly approved stability-aware selection decision.

No official methodology change is authorized by this report.

## 11. Limitations

- Internal clustering metrics do not establish business value.
- Random-sample stability is not external validation.
- Ward stability was assessed against only two other
  hierarchical candidates.
- K-Means and GMM stability remain unassessed.
- The Ward partition is strongly influenced by Children.
- Booking records do not necessarily represent unique customers.
- Results evaluated in different feature representations
  should not be compared without appropriate qualification.
- The original shared experiment logger limitation remains
  a separate integration issue.

## 12. Reproduction

Run from the repository root with the project virtual
environment activated.

python -m src.clustering.explore_preprocessing --output-dir ../Clustering_Preprocessing_Regen_New

python -m src.clustering.assess_stability --output-dir ../Clustering_Stability_Regen_New

python -m src.clustering.compare_preprocessing --output-dir ../Clustering_Adjusted_Regen_New

Each output directory must be empty or nonexistent.

Supplementary records are stored under:

- outputs/clustering/exploratory_preprocessing/
- outputs/clustering/exploratory_stability/
- outputs/clustering/exploratory_comparison/

## 13. Automated Verification

Dedicated supplementary tests verify:

- Exact preprocessing transformations.
- Preservation of unchanged transformed features.
- Partition label invariance.
- Common sample identity.
- Complete search-space coverage.
- Assignment and cluster-size consistency.
- Stability experiment completeness.

Local verification on December 16, 2026:

- Supplementary tests: 6 passed.
- Complete project suite: 258 passed.
- Failures: 0.
- Dependency and Windows CPU detection warnings: 15.

## 14. Review Status

The original implementation was independently reviewed
and merged through PR #6.

The alternative preprocessing experiment was independently
reproduced at commit ba33de0.

The remaining stability and three-algorithm comparison
results require final independent review.

The official methodology, model artifacts and report must
only be updated after the team agrees on the final approach.
