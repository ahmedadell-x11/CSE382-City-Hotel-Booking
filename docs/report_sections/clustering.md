# Clustering — Milestone 1

**Team member:** Omar Medhat Hamdy  
**Branch:** `omar/clustering`

## 1. Objective

The objective of the clustering task is to discover natural customer and booking segments within the City Hotel (H2) dataset using unsupervised machine learning. Customers are grouped according to their booking behavior, party composition, historical booking activity, and reservation preferences without using supervised target variables.

## 2. Feature Selection

A total of 14 source features were selected.

**Numerical features:**

- LeadTime
- StaysInWeekendNights
- StaysInWeekNights
- Adults
- Children
- Babies
- PreviousCancellations
- PreviousBookingsNotCanceled

**Categorical features:**

- ArrivalDateMonth
- Meal
- MarketSegment
- DistributionChannel
- IsRepeatedGuest
- ReservedRoomType

These features were selected to describe customer booking behavior rather than final reservation outcomes.

## 3. Leakage Audit

All 31 original dataset variables were audited. Fourteen features were included, and seventeen were excluded.

Outcome-related variables such as IsCanceled, ADR, ReservationStatus, and ReservationStatusDate were excluded. Variables potentially containing future booking information, including BookingChanges and AssignedRoomType, were also excluded.

The included variables are treated as retrospective proxies for information available at initial booking. Their exact historical availability cannot be guaranteed because the released dataset is not a verified booking-time snapshot.

The complete feature-level audit is available in `docs/leakage/clustering.csv`.

## 4. Sampling and Preprocessing

The shared data loading and cleaning pipeline was used. Exact duplicates were removed according to the team's shared data policy.

A deterministic uniform sample of 5,000 eligible bookings was selected without replacement using random seed 42. Sample rows were sorted by their original row identifiers.

The sample is stored in `outputs/clustering/sample_indices.csv`.

Sample SHA-256:

`27999229766a75c1d0a9c99b8626b942acf7c2b237c1cda3e6a51712070c7fa9`

The preprocessing pipeline includes median imputation and standardization for numerical features, missing-token imputation and one-hot encoding for categorical features.

The preprocessing pipeline was fitted on the clustering comparison sample. No supervised target was supplied during clustering.

## 5. Baseline K-Means Configuration

| Parameter | Value |
|---|---|
| Number of clusters | 4 |
| Initialization | k-means++ |
| Number of initializations | 10 |
| Random state | 42 |
| Algorithm | Lloyd |
| Maximum iterations | 300 |

The baseline configuration was evaluated without hyperparameter optimization.

## 6. Baseline Results

| Metric | Result |
|---|---:|
| Sample size | 5,000 |
| Silhouette Score | 0.123769 |
| Davies–Bouldin Index | 1.828681 |
| Number of clusters | 4 |
| Model fitting time | 0.335433 seconds |

Repeated execution produced identical cluster sizes, evaluation scores, and sample checksum on the development machine.

## 7. Cluster Interpretation

| Cluster | Size | Percentage | Interpretation |
|---|---:|---:|---|
| 0 | 2,189 | 43.78% | Advance-planning travelers |
| 1 | 489 | 9.78% | Family travelers |
| 2 | 11 | 0.22% | Frequent returning guests |
| 3 | 2,311 | 46.22% | Short-stay, shorter-notice travelers |

Cluster 0 contains customers with an average lead time of 121.12 days and an average stay of 4.20 nights.

Cluster 1 is distinguished by an average of 1.44 children per booking, suggesting a family-oriented segment.

Cluster 2 contains frequent returning guests. All bookings belong to repeated guests, with an average of 28.73 previous non-canceled bookings and an average lead time of 4.18 days. Corporate bookings account for approximately 54.55% of this cluster.

Cluster 3 contains customers with a shorter average lead time of 33.47 days and an average stay of 2.08 nights.

Cluster names are descriptive interpretations derived from the observed feature distributions rather than predefined class labels.

## 8. Limitations

The relatively low Silhouette Score indicates weak separation between the discovered clusters.

Additionally, Cluster 2 contains only 11 bookings, representing 0.22% of the comparison sample. This is below the minimum cluster fraction of 1% specified in the experimental protocol.

The baseline result is retained for comparison but does not satisfy the optimized-model acceptance criterion. Further investigation is required to determine whether alternative configurations produce more meaningful and sufficiently sized clusters.

## 9. Reproduction Commands

Run the baseline clustering experiment:

`python -m src.clustering.evaluate`

Generate cluster profiles:

`python -m src.clustering.interpretation`

Generated outputs:

- `outputs/clustering/sample_indices.csv`
- `outputs/clustering/results.csv`
- `outputs/clustering/cluster_assignments.csv`
- `outputs/clustering/cluster_profiles.csv`

## 10. Remaining Work for Milestone 2

- Implement Gaussian Mixture Models and Agglomerative Clustering.
- Evaluate baseline configurations for both remaining algorithms.
- Systematically optimize all three clustering algorithms.
- Reject invalid and undersized cluster configurations during optimization.
- Compare baseline and optimized results using the common sample.
- Refit optimized K-Means on the full eligible dataset.
- Generate PCA-based cluster visualizations and a hierarchical dendrogram.
- Export fitted clustering artifacts.
- Implement automated clustering tests.
- Integrate clustering outputs with the final application.

## 11. Individual Contributions

| Commit | Contribution |
|---|---|
| 352be8c | Clustering configuration and approved feature schema |
| 346d9c2 | Feature decisions and leakage audit |
| 3ef460e | Baseline K-Means model factory |
| 51fcd90 | Deterministic sampling and baseline training |
| 13a0460 | Baseline metrics and cluster assignments |
| 92e67e6 | Cluster profile generation and interpretation |