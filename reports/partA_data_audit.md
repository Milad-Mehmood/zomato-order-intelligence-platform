# Part A · Order data audit

## Cleaning and split

Missing cells cover distance, preparation time, rider load and weather. The raw count excludes literal NA strings until step 2.

| Step | Rows | Missing cells |
| --- | --- | --- |
| Raw | 12400 | 1245 |
| 1. Deduplicate | 12000 | 1200 |
| 2. Standardise strings | 12000 | 1440 |
| 3. Convert types | 12000 | 1440 |
| 4. Remove impossible orders | 11960 | 1437 |
| Flag outliers / train | 9568 | 1148 |
| Flag outliers / test | 2392 | 289 |
| Impute / train_imputed | 9568 | 0 |
| Impute / test_imputed | 2392 | 0 |

All structural checks passed on 11,960 cleaned orders. The 80/20 split stratifies on cancellation with seed 42. Only training data determined the fences, imputations, exploratory statistics and inference. The model inputs train.csv and test.csv retain missing values for pipeline imputation.

Training IQR fences (INR) were -589.00 and 2059.00. Kept 124 training and 30 test orders outside the fences at their original values for anomaly detection.

| Field | Training median or mode |
| --- | --- |
| distance_km | 3.56 |
| prep_time_min | 18.2 |
| rider_load | 2.0 |
| weather | clear |

## Source quality

| Dimension | Defect after deduplication | Distinct rows | Remedy |
| --- | --- | --- | --- |
| Accuracy | 25 zero items, 15 negative distances | 40 | Step 4 removed these orders |
| Completeness | 1165 with blank measurements, 240 weather NA | 1382 | Step 2 exposed missing weather, then imputed after splitting |
| Consistency | 2400 day-first dates, 1438 city variants, 1200 currency strings | 4408 | Step 2 normalised cities, step 3 parsed dates and amounts |
| Timeliness | Outside January–April 2026, including future dates as of December 2026 | 0 | Step 3 parsed both formats and the date assertion passed |

## Imputed training data

Both left joins preserved all 9,568 orders. Neither join had any unmatched keys.

| city | weather | mean_minutes | orders | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683033 | 1332 | 0.059309 |
| Bengaluru | heavy_rain | 65.616429 | 140 | 0.164286 |
| Bengaluru | rain | 57.987857 | 420 | 0.052381 |
| Delhi | clear | 51.38773 | 1304 | 0.052147 |
| Delhi | heavy_rain | 64.714094 | 149 | 0.134228 |
| Delhi | rain | 57.213203 | 409 | 0.046455 |
| Hyderabad | clear | 51.418014 | 1249 | 0.056845 |
| Hyderabad | heavy_rain | 65.838655 | 119 | 0.117647 |
| Hyderabad | rain | 56.650411 | 365 | 0.063014 |
| Mumbai | clear | 51.495473 | 1502 | 0.073236 |
| Mumbai | heavy_rain | 64.61129 | 186 | 0.134409 |
| Mumbai | rain | 58.149884 | 431 | 0.074246 |
| Pune | clear | 51.621429 | 1372 | 0.05102 |
| Pune | heavy_rain | 67.693827 | 162 | 0.160494 |
| Pune | rain | 57.215187 | 428 | 0.056075 |

| city | over_60_pct |
| --- | --- |
| Bengaluru | 30.285412 |
| Delhi | 30.719656 |
| Hyderabad | 29.197923 |
| Mumbai | 30.108542 |
| Pune | 30.020387 |

NumPy mean minutes by weather

| city | clear | heavy_rain | rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683033 | 65.616429 | 57.987857 |
| Delhi | 51.38773 | 64.714094 | 57.213203 |
| Hyderabad | 51.418014 | 65.838655 | 56.650411 |
| Mumbai | 51.495473 | 64.61129 | 58.149884 |
| Pune | 51.621429 | 67.693827 | 57.215187 |

Maximum absolute differences against pandas were 3.553e-15 percentage points for late orders and 1.066e-13 minutes for the mean matrix.

## Skewness and Pearson correlation

| field | original | natural_log |
| --- | --- | --- |
| delivery_time_min | 0.71726 | -0.089204 |
| order_value_inr | 10.577801 | 0.667194 |

Three strongest absolute correlations with delivery time among numeric order inputs

| input | r |
| --- | --- |
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.19145 |

## Inference on imputed training orders

All tests use α = 0.05. The order-level analysis assumes independent observations. Repeated customers and restaurants could reduce the effective sample size.

### Weather

Shapiro–Wilk uses 500 randomly selected orders per group, seed 42. H0 assumes normal delivery times within the group. H1 assumes a departure from normality.

| Weather | Full n | Full mean (min) | Sample W | Sample p |
| --- | --- | --- | --- | --- |
| clear | 6759 | 51.5229 | 0.965823 | 2.17467e-09 |
| rain | 2053 | 57.4687 | 0.982344 | 9.23174e-06 |

Reject normality for clear, rain. Both comparisons use ranks on all relevant training orders. A rank difference need not be a mean difference.

H0 assumes equal delivery time distributions for clear and rainy weather. H1 assumes they differ. Mann–Whitney U = 5216525, p = 3.26992e-65. The observed rain minus clear mean difference is 5.95 minutes. During rain, I would first increase the delivery fee by 2.5% to 5% and use the extra money to deploy additional drivers and riders. If I could not get more riders, I would reduce the delivery radius. I would test this fee range in a pilot to see whether it covers the extra staffing cost.

A Type I error would mean reporting a weather difference when none exists. A Type II error would mean missing a real weather difference.

### City

| city | mean_minutes |
| --- | --- |
| Bengaluru | 54.113636 |
| Delhi | 53.733727 |
| Hyderabad | 53.510271 |
| Mumbai | 54.000236 |
| Pune | 54.168756 |

H0 assumes equal delivery time distributions across the five cities. H1 allows at least one to differ. Kruskal–Wallis H = 2.99359, p = 0.558898. There is insufficient evidence to set different delivery promises by city alone.

### Payment method and cancellation

Observed counts by cancellation status (0 completed, 1 cancelled)

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected counts under independence

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.269022 | 126.730978 |
| cod | 1701.858487 | 119.141513 |
| upi | 4577.541388 | 320.458612 |
| wallet | 852.331104 | 59.668896 |

H0 assumes payment and cancellation are independent. H1 assumes an association. χ²(3) = 182.225, p = 2.91723e-39. Cancellation rates vary with payment method. This association cannot establish causality. In practice, customers choose payment methods and the groups may differ in other ways, such as basket value.

### Mean delivery time

n = 9568, sample mean = 53.91661 minutes, sample SD = 14.55748. Using x̄ ± 1.96s/√n gives a 95% confidence interval of [53.62491, 54.20830] minutes. Over repeated comparable samples, about 95% of intervals built this way would contain the population mean under the sampling assumptions.
