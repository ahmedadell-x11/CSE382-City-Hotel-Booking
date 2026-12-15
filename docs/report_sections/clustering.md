# Task C — Customer and Booking Segmentation

**Responsible member:** Omar Medhat Hamdy  
**Dataset:** H2 — City Hotel Booking Demand  
**Course:** CSE382 — Introduction to Machine Learning

## 1. Objective

The clustering task aims to discover meaningful customer and booking segments using unsupervised machine learning. Unlike regression and classification, clustering does not require predefined target labels.

Three clustering algorithms were implemented and evaluated:

- K-Means Clustering.
- Gaussian Mixture Model (GMM).
- Agglomerative Hierarchical Clustering.

Each algorithm was evaluated using an initial baseline configuration followed by systematic hyperparameter optimization.

## 2. Dataset and Feature Selection

The original H2 dataset contains 79,330 booking records and 31 source variables. Following the shared deterministic cleaning and exact-duplicate removal procedure, 53,428 eligible booking records remained.

Fourteen booking characteristics were selected for clustering.

### Numerical features

| Feature | Purpose |
|---|---|
| LeadTime | Booking planning behavior |
| StaysInWeekendNights | Weekend stay duration |
| StaysInWeekNights | Weekday stay duration |
| Adults | Adult guest composition |
| Children | Family booking characteristics |
| Babies | Infant guest composition |
| PreviousCancellations | Historical cancellation behavior |
| PreviousBookingsNotCanceled | Previous successful booking history |

### Categorical features

| Feature | Purpose |
|---|---|
| ArrivalDateMonth | Seasonal booking patterns |
| Meal | Meal preferences |
| MarketSegment | Customer market characteristics |
| DistributionChannel | Booking channel characteristics |
| IsRepeatedGuest | Returning guest behavior |
| ReservedRoomType | Accommodation preferences |

These features describe booking behavior, guest composition, historical activity, seasonality and customer preferences.

## 3. Leakage Prevention

All 31 source variables were audited before clustering. Fourteen variables were retained and seventeen were excluded.

Supervised targets, including ADR and IsCanceled, were excluded. ReservationStatus and ReservationStatusDate were also excluded because they describe information associated with final reservation outcomes.

The original row identifier was preserved for reproducibility and assignment tracking but was not used as a clustering feature.

Historical booking and cancellation counts were retained under the assumption that they describe information available before the current reservation outcome.

The complete feature audit is available in:

`docs/leakage/clustering.csv`

Clustering was conducted independently of supervised model training, validation, testing and model selection.

## 4. Data Preprocessing

A shared preprocessing pipeline was used to transform the selected booking characteristics.

Numerical features were processed using:

- Median imputation for missing values.
- StandardScaler for numerical feature scaling.

Categorical features were processed using:

- Constant-value imputation with the `__MISSING__` token.
- One-hot encoding.
- Unknown-category handling.
- Minimum category frequency of 10.

The resulting representation was dense and suitable for distance-based clustering and Gaussian mixture estimation.

For the common-sample experiments, preprocessing was fitted on the common comparison sample. For full-data K-Means, a separate preprocessor was fitted on all eligible records.

## 5. Sampling and Experimental Protocol

A deterministic uniform sample of 5,000 eligible bookings was selected without replacement using random seed 42.

The records were sorted by their original row identifiers before and after sampling. All common-sample clustering algorithms used the same booking records and transformed feature representation.

The sample identifiers were saved in:

`outputs/clustering/sample_indices.csv`

Sample SHA-256:

`27999229766a75c1d0a9c99b8626b942acf7c2b237c1cda3e6a51712070c7fa9`

Sampling reduced the computational requirements of hierarchical clustering while maintaining consistent comparisons between algorithms.

K-Means was additionally refitted on the complete eligible dataset.

## 6. Clustering Algorithms

### 6.1 K-Means

K-Means partitions the observations into a predefined number of clusters by minimizing within-cluster squared Euclidean distances.

The algorithm repeatedly assigns observations to their nearest cluster centers and updates those centers using the assigned observations.

K-Means was selected because of its computational efficiency, scalability and straightforward cluster interpretation.

### 6.2 Gaussian Mixture Model

GMM models observations as a mixture of Gaussian probability distributions.

The Expectation-Maximization procedure estimates component parameters and membership probabilities. Unlike K-Means, GMM supports probabilistic cluster membership.

The final cluster assignments were obtained using the component with the highest predicted membership probability.

### 6.3 Agglomerative Hierarchical Clustering

Agglomerative Clustering initially treats each observation as an individual cluster. Clusters are progressively merged according to a selected linkage criterion and distance metric.

Ward, average and complete linkage were investigated.

Hierarchical clustering was performed on the common sample because of its greater computational and memory requirements.

Agglomerative Clustering does not provide native out-of-sample prediction. Therefore, fitted cluster assignments were preserved instead of introducing an unsupported prediction method.

## 7. Baseline Configurations

| Algorithm | Baseline parameters |
|---|---|
| K-Means | n_clusters=4, init=k-means++, n_init=10, random_state=42 |
| GMM | n_components=4, covariance_type=diag, reg_covar=0.000001, random_state=42 |
| Agglomerative | n_clusters=4, linkage=ward, metric=euclidean |

The baseline configurations provided initial reference results for subsequent optimization.

## 8. Evaluation Metrics and Selection Criteria

### Silhouette Score

Silhouette Score evaluates cluster cohesion and separation using the distances between observations and their own and neighboring clusters.

Its values range from -1 to 1, with higher values generally indicating better-defined clusters.

### Davies–Bouldin Index

The Davies–Bouldin Index evaluates within-cluster dispersion relative to between-cluster separation.

Lower values generally indicate more compact and better-separated clusters.

Both evaluation metrics were calculated using Euclidean distances in the shared transformed feature representation, including when alternative fitting distances were investigated.

### Configuration acceptance criteria

Configurations were rejected if they:

- Produced fewer than two clusters.
- Produced singleton-only partitions.
- Contained any cluster smaller than 1% of the comparison sample.
- Failed to fit or produced undefined or nonfinite evaluation metrics.
- Failed the applicable convergence checks.

For 5,000 observations, the minimum acceptable cluster size was 50 bookings.

Valid configurations were ranked by highest Silhouette Score, followed by lowest Davies–Bouldin Index and lexicographic parameter ordering.

No supervised outcome labels were used during optimization.

## 9. Hyperparameter Optimization

Systematic parameter-grid exploration was performed for all three algorithms.

### K-Means search space

| Parameter | Values |
|---|---|
| n_clusters | 2, 3, 4, 5, 6, 8, 10 |
| init | k-means++, random |
| n_init | 10, 20 |

Total configurations: 28.

### GMM search space

| Parameter | Values |
|---|---|
| n_components | 2, 3, 4, 5, 6, 8, 10 |
| covariance_type | diag, tied |
| reg_covar | 0.000001, 0.0001 |

Total configurations: 28.

### Agglomerative search space

| Parameter | Values |
|---|---|
| n_clusters | 2, 3, 4, 5, 6, 8, 10 |
| linkage | ward, average, complete |
| metric | euclidean, manhattan |

Total recorded configurations: 42.

Seven Ward-Manhattan combinations were incompatible and were recorded as failed without fitting because Ward linkage requires Euclidean distance.

### Supplementary hierarchical investigation

All 35 compatible configurations in the original hierarchical search failed the minimum cluster size criterion.

For example, complete linkage with Euclidean distance and two clusters achieved a Silhouette Score of 0.885673 but produced clusters containing 4,997 and 3 bookings. Despite its high internal score, this partition was rejected.

A supplementary experiment investigated cosine distance using average and complete linkage across the original seven cluster counts.

The same features, sample, preprocessing, evaluation metrics and minimum cluster size criterion were retained.

Seven of the fourteen supplementary configurations were accepted. The best supplementary configuration used complete linkage, cosine distance and three clusters.

The cosine-distance extension remains provisional pending approval of the team implementation contract.

### Search summary

| Search | Recorded configurations | Valid configurations |
|---|---:|---:|
| K-Means | 28 | 4 |
| GMM | 28 | 12 |
| Original Agglomerative | 42 | 0 |
| Supplementary Agglomerative | 14 | 7 |
| Total | 112 | 23 |

A total of 105 compatible candidate models were fitted. Seven incompatible configurations were recorded without fitting.

Official search results are stored in `search_results.json`, while supplementary hierarchical experiments are stored separately in `hierarchical_cosine_search.json`.

## 10. Hyperparameter Sensitivity

The following table reports the highest Silhouette Score among acceptable configurations for each investigated cluster count.

A dash indicates that no acceptable configuration was identified.

| Cluster count | K-Means | GMM | Supplementary Agglomerative |
|---:|---:|---:|---:|
| 2 | 0.113550 | 0.254095 | 0.058290 |
| 3 | 0.113933 | 0.068027 | 0.061232 |
| 4 | — | 0.079553 | -0.015204 |
| 5 | — | — | 0.021099 |
| 6 | — | — | 0.028889 |
| 8 | — | — | 0.033452 |
| 10 | — | — | 0.013252 |

Three clusters were selected for K-Means because this configuration achieved the highest Silhouette Score among valid K-Means candidates, although the two-cluster result was very close.

Two components were selected for GMM because they achieved a substantially higher Silhouette Score than the valid three- and four-component configurations.

Three clusters were selected for the supplementary hierarchical model because they achieved the highest valid Silhouette Score within the cosine-distance search.

## 11. Selected Hyperparameters

| Algorithm | Selected parameters |
|---|---|
| K-Means | n_clusters=3, init=random, n_init=10, random_state=42 |
| GMM | n_components=2, covariance_type=diag, reg_covar=0.0001, random_state=42 |
| Agglomerative — supplementary | n_clusters=3, linkage=complete, metric=cosine |

The original hierarchical search produced no valid selected configuration. The supplementary configuration remains provisional.

## 12. Baseline and Optimized Comparison

All results in this section were obtained using the same 5,000-booking comparison sample.

| Algorithm | Configuration | Silhouette | Davies–Bouldin | Clusters | Fit time (s) | Status |
|---|---|---:|---:|---:|---:|---|
| K-Means | Baseline | 0.123769 | 1.828681 | 4 | 0.269460 | Rejected |
| K-Means | Optimized | 0.113933 | 2.246648 | 3 | 0.214654 | Accepted |
| GMM | Baseline | -0.029002 | 4.036730 | 4 | 0.084695 | Accepted |
| GMM | Optimized | 0.254095 | 2.598341 | 2 | 0.064765 | Accepted |
| Agglomerative | Baseline | 0.250070 | 1.106449 | 4 | 1.056005 | Rejected |
| Agglomerative | Supplementary optimized | 0.061232 | 3.075934 | 3 | 0.840350 | Provisional |

### Cluster size comparison

| Algorithm | Configuration | Cluster sizes |
|---|---|---|
| K-Means | Baseline | 2189, 489, 11, 2311 |
| K-Means | Optimized | 2316, 514, 2170 |
| GMM | Baseline | 420, 331, 3436, 813 |
| GMM | Optimized | 469, 4531 |
| Agglomerative | Baseline | 4519, 442, 6, 33 |
| Agglomerative | Supplementary optimized | 2382, 2305, 313 |

GMM achieved the highest Silhouette Score among accepted configurations. Its optimized configuration also substantially improved the Davies–Bouldin Index compared with its baseline.

Optimized K-Means achieved a lower Silhouette Score than its baseline. However, its optimized configuration eliminated the undersized baseline cluster and satisfied the required acceptance criteria.

The supplementary hierarchical configuration similarly traded higher internal scores for acceptable cluster sizes.

The complete comparison is stored in `comparison_summary.csv`. Official experiment records are stored in `results.csv`.

## 13. Full-Data K-Means

The selected K-Means configuration was refitted on all 53,428 eligible booking records using a separately fitted full-data preprocessor.

Internal metrics were evaluated on the original fixed sample of 5,000 bookings transformed using the full-data preprocessor.

| Metric | Common-sample fit | Full-data fit |
|---|---:|---:|
| Training observations | 5000 | 53428 |
| Evaluation observations | 5000 | 5000 |
| Number of clusters | 3 | 3 |
| Silhouette | 0.113933 | 0.123733 |
| Davies–Bouldin | 2.246648 | 2.196826 |
| Model fit time (s) | 0.214654 | 0.913390 |

The full-data cluster sizes were 4,908, 23,908 and 24,612 bookings.

The supplementary evaluation sample cluster sizes were 491, 2,192 and 2,317 bookings.

The full-data results indicate that K-Means can efficiently segment the entire eligible dataset. However, these metrics are maintained as a separate experimental scope and do not replace the common-sample comparison.

The full-data preprocessor and K-Means estimator were exported together as a fitted pipeline.

## 14. PCA Visualization

Principal Component Analysis was applied to the shared transformed comparison sample to produce a two-dimensional visualization.

| Principal component | Explained variance |
|---|---:|
| PC1 | 16.58% |
| PC2 | 12.73% |
| Total | 29.30% |

The same fitted PCA transformation was used to visualize all baseline and optimized configurations.

PCA was used only for visualization and was not used for model optimization or cluster assignment.

Because the first two components retain only 29.30% of the transformed data variance, the plots cannot fully represent the original multidimensional cluster structure.

Figure: `outputs/clustering/clusters_2d.png`

## 15. Hierarchical Dendrogram

A deterministic subset of 500 observations was selected from the common comparison sample using random seed 42.

The dendrogram was constructed using the same transformed representation and complete-linkage cosine-distance configuration identified in the supplementary search.

The dendrogram illustrates the progressive merging of observations and clusters.

The visualization remains supplementary and does not represent the full 5,000-observation hierarchical tree.

Figure: `outputs/clustering/dendrogram.png`

## 16. Cluster Interpretation

Cluster profiles were generated using original booking feature values rather than standardized or PCA-transformed values.

Numerical features were summarized using means and medians. Categorical features were summarized using category proportions.

### 16.1 Optimized K-Means: Common Sample

| Characteristic | Cluster 0 | Cluster 1 | Cluster 2 |
|---|---:|---:|---:|
| Bookings | 2316 | 514 | 2170 |
| Mean lead time (days) | 115.877 | 84.021 | 33.447 |
| Mean adults | 2.135 | 1.899 | 1.592 |
| Mean children | 0.000 | 1.374 | 0.001 |
| Mean total stay (nights) | 4.119 | 3.522 | 2.011 |

**Cluster 0 — Advance-planning travelers:** These bookings have the longest planning period and generally contain approximately two adults without children.

**Cluster 1 — Family travelers:** This cluster has substantially higher average numbers of children and a strong online travel agency presence.

**Cluster 2 — Short-notice travelers:** These guests book closer to their arrival dates, stay for shorter periods and have a higher proportion of repeated guests than the other K-Means clusters.

### 16.2 Optimized GMM

| Characteristic | Cluster 0 | Cluster 1 |
|---|---:|---:|
| Bookings | 469 | 4531 |
| Mean lead time (days) | 39.638 | 80.677 |
| Mean adults | 1.301 | 1.934 |
| Mean total stay (nights) | 2.175 | 3.243 |
| Mean previous successful bookings | 2.213 | 0.000 |
| Repeated guests | 37.95% | 0.00% |

**Cluster 0 — Corporate and returning guests:** Corporate distribution channels account for 60.55% of this cluster. The group has shorter lead times, smaller adult guest groups and greater previous booking activity.

**Cluster 1 — Mainly online non-repeated guests:** Online travel agencies account for 71.37% of this cluster's market segment. Its bookings generally have longer lead times, larger adult guest groups and longer stays.

The optimized GMM produces a useful distinction between guests with greater historical booking activity and the much larger non-repeated guest segment.

### 16.3 Supplementary Agglomerative Clustering

| Characteristic | Cluster 0 | Cluster 1 | Cluster 2 |
|---|---:|---:|---:|
| Bookings | 2382 | 2305 | 313 |
| Mean lead time (days) | 52.985 | 95.766 | 118.812 |
| Mean adults | 2.170 | 1.560 | 1.946 |
| Mean total stay (nights) | 2.914 | 2.766 | 7.662 |

**Cluster 0 — Short-stay online bookers:** This group contains predominantly online travel agency bookings with approximately two adults and relatively short stays.

**Cluster 1 — Advance-planning guests:** This group has longer booking lead times and greater historical booking activity than Cluster 0.

**Cluster 2 — Extended-stay advance bookers:** This group has the longest average booking lead time and stays for approximately 7.66 nights.

The third cluster is particularly interesting because it identifies a smaller extended-stay segment without violating the minimum cluster size criterion.

### 16.4 Full-Data K-Means

| Characteristic | Cluster 0 | Cluster 1 | Cluster 2 |
|---|---:|---:|---:|
| Bookings | 4908 | 23908 | 24612 |
| Mean lead time (days) | 85.472 | 121.839 | 33.227 |
| Mean children | 1.429 | 0.001 | 0.000 |
| Mean total stay (nights) | 3.301 | 4.179 | 2.113 |

The full-data model identifies family travelers, advance-planning travelers and short-notice travelers.

These profiles are consistent with the general characteristics observed in the common-sample K-Means model. Cluster identifiers changed between independently fitted models and should not be interpreted as permanent customer labels.

All baseline and optimized profiles are available in the generated profile tables.

## 17. Potential Business Applications

The discovered booking segments could support:

- Family-oriented accommodation and package planning.
- Advance-booking promotions.
- Short-notice booking offers.
- Corporate customer relationship management.
- Extended-stay accommodation packages.

These applications represent potential uses of the discovered patterns. Their commercial effectiveness was not evaluated experimentally.

## 18. Limitations

The clustering results have several limitations:

- Most accepted Silhouette Scores indicate relatively weak cluster separation.
- Internal metrics may favor highly imbalanced partitions.
- The minimum cluster size criterion prevents very small groups from dominating model selection.
- Standardization and one-hot encoding influence the geometry of the transformed feature space.
- The hierarchical comparison uses 5,000 observations rather than the full dataset.
- The dendrogram uses a further reduced subset of 500 observations.
- Two-dimensional PCA retains only 29.30% of the transformed data variance.
- Exact-duplicate removal may discard some legitimate repeated bookings.
- Cluster membership stability across alternative samples or time periods was not evaluated.
- Cluster names are descriptive interpretations rather than verified customer classifications.
- The supplementary cosine-distance configuration requires team approval before being promoted to the official optimized hierarchical configuration.

## 19. Artifact Export

The following fitted artifacts were generated and successfully reloaded:

| Artifact | Purpose |
|---|---|
| preprocessor.joblib | Common-sample fitted preprocessor |
| kmeans.joblib | Full-data preprocessing and K-Means pipeline |
| gmm.joblib | Optimized common-sample GMM |
| agglomerative_cosine.joblib | Provisional hierarchical model |
| pca_2d.joblib | Common-sample fitted PCA transformation |

All artifacts are stored locally under `artifacts/clustering/`.

The required official `agglomerative.joblib` artifact remains pending approval of the supplementary hierarchical configuration.

Serialized model binaries are excluded from the submitted source repository archive.

## 20. Reproducibility

The clustering workflow uses Python 3.12 and the project's pinned dependencies, including scikit-learn 1.5.2.

After installing the project dependencies and completing the shared dataset preparation, run the following commands from the repository root in the listed order:

```text
python -m src.clustering.evaluate
python -m src.clustering.optimize
python -m src.clustering.explore_hierarchical
python -m src.clustering.compare
python -m src.clustering.visualize
python -m src.clustering.evaluate_full
python -m src.clustering.export_artifacts
python -m pytest tests/test_clustering.py -v
python -m pytest -q
```

The full-data evaluation command also regenerates the cluster profile tables.

The baseline evaluation and common-sample comparison commands overwrite their corresponding result tables. Therefore, the complete regeneration sequence should be executed in order.

Generated fitting times may vary according to the execution environment.

## 21. Testing and Verification

Twenty clustering-specific automated test cases were implemented.

The tests cover:

- Clustering feature schema and outcome exclusion.
- Model factory behavior.
- Deterministic sampling and sample hashes.
- Hyperparameter search coverage.
- Configuration acceptance and selection rules.
- Common-sample and full-data assignments.
- Cluster profile consistency.
- Provisional hierarchical result separation.
- Fitted artifact reloading.
- GMM membership probability normalization.
- PCA transformation validity.
- Absence of unsupported hierarchical prediction.

Local testing results:

| Test suite | Passed | Failed |
|---|---:|---:|
| Clustering tests | 20 | 0 |
| Existing foundation tests | 172 | 0 |
| Combined test suite | 192 | 0 |

All artifact reload tests passed without skips in the local environment. One nonfatal Windows CPU detection warning was reported.

## 22. Conclusion

Three distinct clustering algorithms were implemented and systematically evaluated using outcome-free booking characteristics.

GMM achieved the highest valid common-sample Silhouette Score of 0.254095, identifying corporate and returning guests separately from a larger group of mainly online non-repeated guests.

K-Means produced interpretable family, advance-planning and short-notice booking segments and successfully scaled to all 53,428 eligible observations.

The original hierarchical search demonstrated the limitations of relying exclusively on internal clustering scores. The supplementary cosine-distance investigation produced acceptable cluster sizes while maintaining the original experimental protocol and rejection criteria.

The supplementary hierarchical configuration remains provisional pending team approval.

Overall, the clustering analysis provides meaningful exploratory booking segmentation, supported by reproducible experiments, visualizations, descriptive profiles, fitted artifacts and automated integrity tests.