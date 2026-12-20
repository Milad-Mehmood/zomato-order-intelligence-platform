# Customer intelligence

## Customer groups

K-means used 10 initialisations per K and seed 42 on four standardised customer features.
The Dunn index divides the shortest Euclidean distance between different groups by the largest distance within any group.

| K | Within-cluster sum of squares | Dunn index |
| --- | --- | --- |
| 2 | 3587.043 | 0.174048 |
| 3 | 900.643 | 0.334182 |
| 4 | 811.791 | 0.010842 |
| 5 | 741.751 | 0.013770 |
| 6 | 702.149 | 0.028165 |
| 7 | 667.213 | 0.028165 |

K = 3 has the highest Dunn index and sits at the elbow. Moving from two groups to three reduces the within-group sum of squares by 74.9%. Adding a fourth saves only 9.9% and puts some very similar customers in separate groups.

### Group means in the original units

| Segment | Customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | Action |
| --- | --- | --- | --- | --- | --- | --- |
| Late-night large baskets | 338 | 5.0760 | 647.2679 | 0.1501 | 0.4016 | I would deploy additional riders during late-night hours. |
| Occasional small baskets | 842 | 3.0630 | 280.6185 | 0.1008 | 0.0545 | I would offer discounts to encourage these customers to order more frequently. |
| Frequent deal users | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 | I would introduce a loyalty programme with rewards after every five orders. |

### Principal components

| Component | Variance ratio | Cumulative |
| --- | --- | --- |
| 1 | 0.53410529 | 0.53410529 |
| 2 | 0.40457350 | 0.93867879 |
| 3 | 0.03369914 | 0.97237793 |
| 4 | 0.02762207 | 1.00000000 |

The first 3 components retain at least 95% of variance. These coordinates project the fitted cluster centres using PCA on the same standardised features.

| Segment | PC1 | PC2 |
| --- | --- | --- |
| Late-night large baskets | 1.43396 | 2.23046 |
| Occasional small baskets | -1.51058 | 0.03981 |
| Frequent deal users | 1.26972 | -1.27002 |

The two-dimensional projection discards 6.13% of the variance, so customers near the same point can still have different habits. PCA captures linear variation and cannot establish whether any group will respond to a particular offer.

## Unusual baskets

This retrospective check pools 11,960 cleaned train and test orders and fills missing numeric inputs with pooled medians. The injected IDs are opened only for scoring. Of 120 injected baskets, 120 remain after cleaning.

The first two rules use order value alone. The IQR fences extend 1.5 IQR beyond each quartile. Isolation forest uses items, value, distance, preparation time and rider load.

| Method | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Absolute z-score > 3 | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR fences | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest (0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

### Sensitivity to isolation forest contamination

| Contamination | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

I would use the absolute z-score rule but would not rely on it alone. It caught 120 injected baskets in 120 alerts. The 1% isolation forest caught 117 in 120 alerts. Part A's training value skewness of 10.5778 signals a strong right tail. Such skew can generate false alarms, and frequent extremes can inflate the mean and standard deviation enough to mask unusual orders. Neither problem caused an error here because the injected baskets sit well beyond ordinary purchases. I would first test it on real-world data and manually verify flagged orders before taking any action.

## Restaurant recommendations

The separate panel has 19,694 ratings and 2,996 active users. Across the full 3,000 by 80 panel, 91.7942% of cells are empty. The random split with seed 42 gave 15,755 training ratings and 3,939 held-out ratings.

Only training ratings determined user means and item similarities. Unrated entries became zero after mean centring. For each target restaurant, the predictor takes up to ten restaurants rated by that user with the highest positive column cosine similarities, breaking ties by smaller ID. It adds the similarity-weighted sum of centred ratings divided by the sum of absolute weights to the user's mean. Without a positive neighbour it uses the user mean. Without user history it uses the training global mean.

| Predictor | Held-out RMSE |
| --- | --- |
| Global mean | 1.175105 |
| Item neighbours | 1.005450 |

Even with sparse histories, each restaurant receives an average of 196.9 training ratings. Shared ratings provide enough information about taste to beat the global mean, although individual users may still have too few ratings to distinguish restaurants.

### Five unseen restaurants per user

For these lists only, the model was refitted on all ratings and excluded every known restaurant per user. Ratings are compared at six decimal places, then smaller restaurant IDs win ties.

| Panel user | Rank | Restaurant | Predicted rating |
| --- | --- | --- | --- |
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |

User 3 supplied only 3 ratings (2, 4, 2). Their mean is 2.666667. The five tied predictions of 4.000000 come from positive neighbours, so the user-mean fallback does not apply. The smaller restaurant IDs determine the ordering of the tie.
