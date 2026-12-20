# Task C — Customer and Booking Segmentation

**Responsible member:** Omar Medhat Hamdy  
**Dataset:** H2 — City Hotel Booking Demand  
**Course:** CSE382 — Introduction to Machine Learning

## 1. Objective

The objective is to discover meaningful booking segments through unsupervised learning using K-Means, Gaussian Mixture Models (GMM), and Agglomerative Hierarchical Clustering.

All algorithms were evaluated using comparable baseline configurations, systematic hyperparameter optimization and a common booking sample.

## 2. Dataset and Leakage Prevention

The original dataset contains 79,330 bookings and 31 variables. The shared cleaning and duplicate-removal procedure retained 53,428 eligible bookings.

The following 14 booking characteristics were used:

| Numerical features | Categorical features |
|---|---|
| LeadTime | ArrivalDateMonth |
| StaysInWeekendNights | Meal |
| StaysInWeekNights | MarketSegment |
| Adults | DistributionChannel |
| Children | IsRepeatedGuest |
| Babies | ReservedRoomType |
| PreviousCancellations | |
| PreviousBookingsNotCanceled | |

ADR, IsCanceled, ReservationStatus and ReservationStatusDate were excluded to prevent outcome-related leakage. Row identifiers were retained for reproducibility but not used for clustering.

Historical booking counts were treated as information available before the current booking outcome.

The feature-level audit is available in `docs/leakage/clustering.csv`.

## 3. Preprocessing and Methodology Investigation

The original preprocessing standardized all eight numerical features after median imputation. Categorical variables were imputed and one-hot encoded, with a minimum category frequency of ten and unknown-category handling.

However, standardization disproportionately amplified rare nonzero values in Babies, PreviousCancellations and PreviousBookingsNotCanceled. This caused distance-based hierarchical clustering to isolate small groups.

The original hierarchical search evaluated 42 candidates:

- 35 compatible configurations violated the minimum cluster-size requirement.
- Seven Ward-Manhattan combinations were incompatible.
- No configuration satisfied all acceptance criteria.

A supplementary cosine-distance experiment evaluated 14 additional configurations. Seven were accepted, but the best silhouette was only approximately 0.0612.

Instead of relaxing the acceptance rules, an alternative preprocessing methodology was investigated and subsequently approved.

| Feature | Final transformation |
|---|---|
| PreviousCancellations | Median imputation followed by log1p |
| PreviousBookingsNotCanceled | Median imputation followed by log1p |
| Babies | Median-imputed count without standardization |
| Other numerical features | Median imputation and standardization |
| Categorical features | Original one-hot encoding procedure |

The adjusted representation retains all 14 source features without removing bookings or rare observations. It compresses historical count magnitudes while avoiding excessive weighting of the rare baby-count feature.

The official preprocessing identifier is `schema_v1:adjusted:dense`.

All three algorithms use the same adjusted representation for fair comparison. The common sample produces 44 transformed features.

The original experiments remain preserved under `outputs/clustering/original_methodology/`. Supplementary investigation records are preserved separately, with details in `clustering_supplementary.md`.

## 4. Experimental Protocol

A uniform sample of 5,000 eligible bookings was selected without replacement using random seed 42. Original row identifiers were sorted before and after sampling.

All common-sample models and preprocessing were fitted on these same observations.

Sample SHA-256:
`27999229766a75c1d0a9c99b8626b942acf7c2b237c1cda3e6a51712070c7fa9`

K-Means was additionally refitted on the complete eligible dataset using a separately fitted full-data preprocessor.

The minimum accepted cluster fraction remained 1%, corresponding to at least 50 bookings on the common sample.

## 5. Clustering Algorithms

K-Means minimizes within-cluster squared Euclidean distances by alternating cluster assignment and centroid updates.

GMM estimates probabilistic Gaussian mixture components using expectation-maximization. Final labels are obtained from the most probable component.

Agglomerative clustering progressively merges observations according to a linkage criterion and distance metric. Ward, average and complete linkage were evaluated.

Agglomerative clustering does not support native prediction for unseen bookings. Its artifact therefore represents fitted common-sample assignments rather than a predictive model.

## 6. Baseline Configurations

| Algorithm | Baseline parameters |
|---|---|
| K-Means | n_clusters=4, init=k-means++, n_init=10 |
| GMM | n_components=4, covariance_type=diag, reg_covar=0.000001 |
| Agglomerative | n_clusters=4, linkage=ward, metric=euclidean |

Random seed 42 was used where supported.

## 7. Evaluation and Acceptance Criteria

Silhouette measures cohesion and separation, ranging from -1 to 1. Higher values indicate better-separated clusters.

Davies-Bouldin measures within-cluster dispersion relative to separation. Lower values are preferred.

Common-sample silhouette and Davies-Bouldin are evaluated in the adjusted feature space using Euclidean-based metrics for consistent comparison.

Candidates must produce finite metrics, at least two clusters, and no cluster below the 1% minimum fraction. GMM must converge. Incompatible configurations and rejected candidates are preserved with their rejection reasons.

The systematic search selects the highest accepted silhouette, with Davies-Bouldin and deterministic parameter ordering used for tie-breaking. Hierarchical final selection additionally considers the approved stability evidence.

## 8. Hyperparameter Optimization

The original approved search spaces were retained without expansion.

| Algorithm | Search space | Candidates | Accepted |
|---|---|---:|---:|
| K-Means | k={2,3,4,5,6,8,10}; init={k-means++,random}; n_init={10,20} | 28 | 28 |
| GMM | components={2,3,4,5,6,8,10}; covariance={diag,tied}; reg_covar={0.000001,0.0001} | 28 | 20 |
| Agglomerative | k={2,3,4,5,6,8,10}; linkage={ward,average,complete}; metric={euclidean,manhattan} | 42 | 8 |
| Total | | 98 | 56 |

All 98 official candidate records were reproduced against the supplementary adjusted-preprocessing experiment, preserving parameters, metrics, rejection reasons and sample identity. Execution times were not required to match.

### Hyperparameter sensitivity

K-Means achieved its strongest accepted silhouette at five clusters (0.151553), closely followed by four clusters (0.150713). Increasing the number of clusters beyond five did not improve the best silhouette.

All 14 diagonal-covariance GMM configurations were accepted, compared with six of 14 tied-covariance configurations. The best tied-covariance model achieved 0.164504, compared with 0.144439 for the best diagonal model.

Ward linkage produced seven accepted configurations, complete linkage produced one accepted configuration, and average linkage produced none. The seven incompatible Ward-Manhattan configurations remained rejected.

## 9. Stability-Supported Hierarchical Selection

The highest accepted hierarchical silhouette was obtained using Complete-Manhattan with two clusters:

- Euclidean-based silhouette in adjusted space: 0.314362.
- Davies-Bouldin: 1.432508.
- Cluster sizes: 122 and 4,878.
- Original standardized-space silhouette for these labels: 0.310948.
- Manhattan-distance silhouette: 0.263541.

However, these clusters were unstable across independent samples and reference subsamples.

| Candidate | Accepted independent samples | Accepted subsamples | Mean independent ARI | Mean subsample ARI |
|---|---:|---:|---:|---:|
| Complete-Manhattan | 0/5 | 2/5 | 0.2165 | 0.5059 |
| Ward-Euclidean | 5/5 | 5/5 | 0.9651 | 0.9663 |

The Complete-Manhattan independent-sample ARI is based on comparable overlapping observations in the available applicable runs and should not be interpreted as evidence that the size constraint passed.

Ward-Euclidean also produced minority-cluster Jaccard similarities of approximately 0.9499 and 0.9503 across the two stability experiments.

Consequently, the approved final hierarchical configuration is Ward-Euclidean with two clusters. This decision prioritizes stability and cluster-size reliability over the highest reference-sample silhouette.

The original search winner remains unchanged in `search_results.json`. The distinct final model selection is documented in `model_selection.json`.

## 10. Final Selected Hyperparameters

| Algorithm | Selected parameters |
|---|---|
| K-Means | n_clusters=5, init=random, n_init=10 |
| GMM | n_components=2, covariance_type=tied, reg_covar=0.0001 |
| Agglomerative | n_clusters=2, linkage=ward, metric=euclidean |

## 11. Official Common-Sample Results

| Algorithm | Configuration | Silhouette ↑ | Davies-Bouldin ↓ | Clusters | Smallest cluster |
|---|---|---:|---:|---:|---:|
| K-Means | Baseline | 0.150713 | 1.942458 | 4 | 463 |
| K-Means | Selected | 0.151553 | 1.786379 | 5 | 445 |
| GMM | Baseline | 0.023237 | 4.832937 | 4 | 81 |
| GMM | Selected | 0.164504 | 2.224913 | 2 | 1026 |
| Agglomerative | Baseline | 0.151859 | 1.831514 | 4 | 334 |
| Agglomerative | Selected | 0.257207 | 1.566136 | 2 | 451 |

All six official configurations satisfy the acceptance criteria.

Ward provides the strongest selected internal metrics. K-Means provides more granular booking segments and supports efficient full-data training.

The adjusted GMM does not outperform the original standardized GMM on silhouette, illustrating that the methodology change does not uniformly improve every metric. Scores across different feature geometries should be interpreted carefully.

The original standardized results are retained rather than replaced without evidence.

## 12. Cluster Interpretation

Profiles use the original booking variables, not transformed feature values.

Cluster identifiers are arbitrary labels. The following names describe observed characteristics, not externally validated customer classes.

### K-Means — common sample

| Cluster | Bookings | Interpretation and supporting evidence |
|---|---:|---|
| 0 | 589 | Longer-stay bookings; mean total stay 6.88 nights |
| 1 | 445 | Bookings with children; mean 1.48 children |
| 2 | 2345 | Predominantly two-adult, shorter-lead-time bookings; mean lead time 43.77 days |
| 3 | 766 | Early-planning bookings; mean lead time 217.52 days |
| 4 | 855 | Predominantly single-adult bookings; mean 0.98 adults and 1.09 previous uncancelled bookings |

### Gaussian Mixture Model

| Cluster | Bookings | Interpretation |
|---|---:|---|
| 0 | 1026 | Predominantly single-adult bookings, shorter lead time (50.96 days), and greater historical booking activity (0.91 previous uncancelled bookings on average) |
| 1 | 3974 | Larger adult parties (2.11 adults on average), longer lead time (83.51 days), and much less historical booking activity |

Cluster 0 includes approximately 13.5% repeated guests, compared with approximately 1.0% in cluster 1.

### Agglomerative Clustering

| Cluster | Bookings | Interpretation |
|---|---:|---|
| 0 | 4549 | Bookings predominantly without children; mean 0.011 children |
| 1 | 451 | Bookings with children; mean 1.461 children |

The second cluster has a higher share of Online TA bookings (77.2% versus 64.7%) and bed-and-breakfast meal plans (89.1% versus 75.2%).

Both groups have approximately two adults per booking. Children are the most prominent numerical distinction between them.

## 13. Full-Data K-Means

The selected K-Means configuration was refitted on all 53,428 eligible bookings.

The separately fitted full-data representation was evaluated using the same fixed 5,000 booking identifiers.

| Metric | Result |
|---|---:|
| Training bookings | 53,428 |
| Evaluation bookings | 5,000 |
| Clusters | 5 |
| Silhouette | 0.141363 |
| Davies-Bouldin | 1.861864 |
| Smallest full-data cluster fraction | 8.80% |

The evaluation sample is contained in the full-data training set; these are descriptive internal metrics, not independent out-of-sample performance estimates.

| Cluster | Bookings | Percentage | Interpretation |
|---|---:|---:|---|
| 0 | 4,700 | 8.80% | Bookings with children; mean 1.448 children |
| 1 | 12,132 | 22.71% | Longer-stay bookings; mean total stay 5.09 nights |
| 2 | 9,112 | 17.05% | Predominantly single-adult bookings; mean lead time 32.63 days and 0.986 previous uncancelled bookings |
| 3 | 20,103 | 37.63% | Predominantly two-adult, shorter-stay bookings; mean 2.38 nights and 45.24-day lead time |
| 4 | 7,381 | 13.81% | Early-planning bookings; mean lead time 228.86 days |
| Total | 53,428 | 100% | |

The resulting full-data clusters resemble the common-sample descriptive patterns, although their labels and memberships are not directly interchangeable.

## 14. Visualizations

The PCA scatter plot compares the six official configurations using one common two-dimensional projection.

- PC1 explains 19.91% of variance.
- PC2 explains 13.66% of variance.
- Combined explained variance: 33.57%.

PCA is used exclusively for visualization. The clustering models are fitted on the complete adjusted feature representation.

Figure: `outputs/clustering/clusters_2d.png`

The hierarchical dendrogram uses Ward linkage and Euclidean distance on a deterministic subset of 500 common-sample bookings. It is an illustrative subset dendrogram rather than the complete fitted 5,000-observation hierarchy.

Figure: `outputs/clustering/dendrogram.png`

## 15. Business Applications

The discovered patterns may support differentiated hotel service planning, family-oriented offers, longer-stay packages, early-booking campaigns and analysis of booking-channel preferences.

These are exploratory applications. The model does not establish causal effects or predict booking cancellation, revenue or customer value.

## 16. Limitations

- Internal silhouette values remain modest and indicate overlapping segments.
- Categorical encoding and numerical transformations influence the distance geometry.
- The hierarchical model represents a sample rather than the full dataset.
- The stability analysis supports Ward but does not establish a universal clustering solution.
- Full-data K-Means evaluation is descriptive rather than independent validation.
- Booking-level clusters should not be interpreted as uniquely identified customers.
- No external ground-truth segmentation is available.

## 17. Fitted Artifacts

| Artifact | Purpose |
|---|---|
| preprocessor.joblib | Common-sample adjusted preprocessing |
| kmeans.joblib | Full-data preprocessing and five-cluster K-Means pipeline |
| gmm.joblib | Selected two-component GMM |
| agglomerative.joblib | Selected two-cluster Ward-Euclidean model |
| pca_2d.joblib | Fitted common-sample PCA projection |

Artifacts are stored locally in `artifacts/clustering/` and regenerated from the reproducible workflow. All five passed reload checks.

GMM prediction requires the fitted common-sample preprocessor. The hierarchical estimator exposes fitted labels but no native prediction method.

## 18. Reproducibility and Verification

The official workflow is:

```bash
python -m src.clustering.evaluate
python -m src.clustering.optimize
python -m src.clustering.compare
python -m src.clustering.evaluate_full
python -m src.clustering.visualize
python -m src.clustering.export_artifacts
python -m pytest -q
```

The supplementary investigation modules are separate historical experiments and are not required for normal artifact regeneration.

The completed outputs contain:

- 98 hyperparameter candidate records.
- Seven official evaluation records.
- 30,000 common-sample cluster assignments.
- 53,428 full-data cluster assignments.
- 83,428 assignments in total.
- Original-feature cluster profiles and model-selection evidence.
- Archived original experiments and supplementary investigation outputs.

All 39 clustering-specific automated tests and 382 project tests passed during final integration. All five fitted artifacts were reloaded successfully.

## 19. Conclusion

The final methodology preserves the original search spaces, all 14 approved features, the common sample and the minimum cluster-size constraint.

The adjusted preprocessing resolves the original hierarchical acceptance problem without suppressing rejected experimental evidence. Stability analysis supports the Ward-Euclidean selection despite the higher reference-sample silhouette of Complete-Manhattan.

The three algorithms provide complementary booking-segmentation perspectives, with a five-cluster K-Means solution additionally fitted on all eligible bookings.
