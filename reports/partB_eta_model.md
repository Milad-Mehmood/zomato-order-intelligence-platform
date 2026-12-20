# Delivery time at checkout

Estimate the continuous target `delivery_time_min` for each order. RMSE is in minutes and gives larger errors more weight. The goal is to lower test RMSE by at least 30% against predicting the training mean on every order.

## Order-time availability and leakage register

|Column|Decision|Reason|
|---|---|---|
|order_id|Exclude|Transaction identifier with no reusable signal|
|customer_id|Exclude|Avoid memorising repeat customers|
|restaurant_id|Transform|Join static restaurant attributes and count training orders. The raw ID has no numeric ordering|
|order_ts|Transform|Use hour, peak from 19 through 21 and sine and cosine of the hour. Drop the timestamp itself|
|prep_time_min|Exclude|Actual preparation duration is unknown at checkout. The restaurant's historical average is available|
|rider_load|Keep|Assume dispatch supplies the current queue length when quoting the ETA. Refit without this input if dispatch happens later|
|delivery_time_min|Exclude|Target measured after the prediction|
|cancelled|Exclude|Later outcome|
|refund_issued|Exclude|Post-order refund decision|
|is_value_outlier|Exclude|Derived audit flag reserved for basket analysis|
|items|Full design only|Basket size is known but the simpler dispatch comparison omits basket data|
|order_value_inr|Full design only|Price includes cuisine and price-tier effects unrelated to route length|
|payment_mode|Full design only|Checkout method does not directly measure preparation or travel|
|promo_used|Full design only|A discount changes price without measuring kitchen workload|
|city|Full design only|Test whether route length and weather suffice without city-specific offsets|
|distance_km|Keep|Route length is estimated from the checkout address|
|weather|Keep|The current weather feed is available before dispatch|

The restaurant counts come from the entire training split. They use no target, never include test orders and travel with the saved transformer. Unseen IDs get zero. Wet distance multiplies kilometres by a rain or heavy rain indicator. Distance bands use fixed cut points of 3 and 7 km.

All candidate fits use the same pipeline transformations. Within each fold, fit median imputation and standardisation for numeric columns, mode imputation and one-hot encoding for categories. Unknown categories are ignored. The linear design drops the first level of each category to remove redundancy with the intercept. Including that intercept, matrix rank was **31 of 31**.

## Feature comparison

Every pipeline starts with the same feature builder. The full linear, neighbour and tree comparisons assess restaurant frequency, hour and its sine and cosine, peak, wet distance and distance bands alongside other order attributes. The selected pipeline still computes those columns for consistency. Its column transformer passes only the selected subset to the estimator. The dispatch design keeps only distance, rider load, historical average preparation time, the peak flag and weather. These are available at checkout and represent travel, kitchen time and demand. It omits basket size and value, promotion, payment mode and city because they have no direct role in this narrower model of travel and preparation. Both designs also have a variant with missingness indicators for distance, weather and load. The flags allow a separate adjustment when an imputed value would otherwise look identical to an observed one. They use no outcome information.

Mean training-fold RMSE by Ridge penalty and design, evaluated on identical folds. The full linear design is the reference for the ordinary least squares and regularisation diagnostics below. The selected design is recorded in the FINAL row. The winning dispatch design with missingness flags has **9 columns** after encoding weather relative to clear. Its rank including the intercept is **10 of 10**. Training-fold RMSE fell from 5.41402 minutes for the best full-design Lasso to 5.38644 for the winner. The gap is small compared with the variation between folds. The original model was already evaluated on this test split, so the comparison is a repeat evaluation on a known benchmark. Only training-fold RMSE determined the new selection.

|      alpha |   dispatch |   dispatch_missing |   linear |   linear_missing |
|-----------:|-----------:|-------------------:|---------:|-----------------:|
|    0.00010 |    5.41153 |            5.38644 |  5.41779 |          5.39479 |
|    0.00100 |    5.41153 |            5.38644 |  5.41779 |          5.39479 |
|    0.01000 |    5.41153 |            5.38644 |  5.41779 |          5.39479 |
|    0.10000 |    5.41153 |            5.38644 |  5.41779 |          5.39478 |
|    1.00000 |    5.41153 |            5.38644 |  5.41776 |          5.39475 |
|   10.00000 |    5.41202 |            5.38694 |  5.41857 |          5.39552 |
|  100.00000 |    5.45007 |            5.42581 |  5.47925 |          5.45601 |
| 1000.00000 |    6.19610 |            6.18354 |  6.00922 |          5.98588 |

## Model selection

Each family used the same five shuffled training folds with seed 42. Each logged validation RMSE came from fitting on the same random 80% of training and predicting the other 20% (seed 42). The random forest and early stopping used this split too. Model choice used the lowest mean fold RMSE. Validation results are development estimates, especially for the early-stopped candidate. Only after selection did the final pipeline refit on all training orders and score the test orders.

Best configuration per family, in minutes, from 87 candidates. The experiment log holds the complete search.

| run_id   | model                 |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:---------|:----------------------|---------------:|--------------:|-----------:|
| ETA082   | Ridge                 |        5.38644 |       0.16224 |    5.39207 |
| ETA028   | Lasso                 |        5.41402 |       0.16941 |    5.41141 |
| ETA035   | ElasticNet            |        5.41741 |       0.17008 |    5.42021 |
| ETA002   | LinearRegression      |        5.41779 |       0.17012 |    5.42321 |
| ETA054   | XGBRegressor          |        5.52893 |       0.18050 |    5.49619 |
| ETA042   | RandomForestRegressor |        5.87802 |       0.16158 |    5.82314 |
| ETA009   | KNeighborsRegressor   |        7.30579 |       0.24444 |    7.24542 |
| ETA001   | DummyRegressor        |       14.55510 |       0.29125 |   14.30930 |

### Neighbours and ordinary least squares

The selected neighbour count is 15.

|        k |   cv_rmse_mean |
|---------:|---------------:|
|  3.00000 |        8.12337 |
|  5.00000 |        7.64490 |
|  7.00000 |        7.47135 |
|  9.00000 |        7.38581 |
| 11.00000 |        7.33507 |
| 13.00000 |        7.31339 |
| 15.00000 |        7.30579 |
| 17.00000 |        7.31540 |
| 19.00000 |        7.33183 |
| 21.00000 |        7.34870 |
| 23.00000 |        7.36151 |
| 25.00000 |        7.36756 |
| 27.00000 |        7.38255 |
| 29.00000 |        7.39060 |
| 31.00000 |        7.40633 |

The three largest absolute ordinary least squares coefficients below are changes in fitted minutes holding other design columns fixed. The weather entries use clear weather as the reference. Distance also affects the interaction and band, so its coefficient alone describes only the standardised distance term.

| Feature            |   Minutes | Change                                        |
|:-------------------|----------:|:----------------------------------------------|
| weather_heavy_rain |  14.03541 | heavy_rain compared with clear                |
| distance_km        |  10.99784 | One training SD higher (2.711 original units) |
| weather_rain       |   5.96065 | rain compared with clear                      |

### Regularisation

Exhaustive logarithmic grid, mean five-fold RMSE in minutes. ElasticNet used an L1 ratio of 0.5.

|      alpha |   ElasticNet |    Lasso |   Ridge |
|-----------:|-------------:|---------:|--------:|
|    0.00010 |      5.41773 |  5.41770 | 5.41779 |
|    0.00100 |      5.41741 |  5.41693 | 5.41779 |
|    0.01000 |      5.43052 |  5.41402 | 5.41779 |
|    0.10000 |      5.74303 |  5.46051 | 5.41779 |
|    1.00000 |      7.58505 |  6.48769 | 5.41776 |
|   10.00000 |     13.64794 | 13.50313 | 5.41857 |
|  100.00000 |     14.55510 | 14.55510 | 5.47925 |
| 1000.00000 |     14.55510 | 14.55510 | 6.00922 |

Selected penalties by lowest mean RMSE were ElasticNet 0.001, Lasso 0.01, Ridge 1. Lasso set 11 coefficients exactly to zero (items, rating, hour, hour_sin, restaurant_frequency, city_Delhi, city_Mumbai, city_Pune, payment_mode_cod, payment_mode_wallet, cuisine_Pizza). A dropped dummy contributes no fitted difference from the reference category. The absolute-value penalty has a corner at zero, which lets a range of small gradients give exactly zero coefficients. Ridge's smooth quadratic penalty generally shrinks those coefficients without removing them.

### Ensembles

The forest's out-of-bag R² was 0.83562 and its validation R² was 0.83436, a signed OOB minus validation gap of +0.00125. The first ranking uses the share of training impurity reduction. The second measures the increase in validation RMSE after independently shuffling one column five times. Continuous columns offer more candidate splits and correlated features can substitute for one another when permuted, so the rankings can differ.

| Impurity rank   |   Share | Permutation rank   |   RMSE increase (min) |
|:----------------|--------:|:-------------------|----------------------:|
| distance_km     | 0.68677 | distance_km        |               9.84379 |
| avg_prep_min    | 0.12966 | avg_prep_min       |               2.87020 |
| wet_distance    | 0.05825 | wet_distance       |               1.34996 |
| rider_load      | 0.02849 | peak               |               0.69844 |
| peak            | 0.02423 | rider_load         |               0.68702 |

XGBoost used 20 randomly sampled configurations (seed 42). A separate development fit with a cap of 1,000 rounds and patience 20 selected zero-based iteration 187. Its 188 trees were then evaluated as a fixed configuration. No cross-validated fit used early stopping.

Run ETA087 records both steps of this search. The validation RMSE was 5.519286 minutes. The script checks that the early-stopped model and the fixed-length refit agree on validation predictions and RMSE within 0.000001 minutes. The fold mean of 5.532709 minutes and standard deviation of 0.175424 minutes are for the fixed tree count. The development split overlaps the folds, so this score is a tuning result and can be optimistic.

## Held-out performance

The training-mean baseline achieved 14.74962 minutes RMSE. The 30% improvement target requires RMSE at or below 10.32474 minutes. The FINAL run (Full training refit of ETA082, profile dispatch_missing), Ridge with parameters `{"alpha": 0.1}`, scored **5.55610 minutes RMSE**, a 62.33% reduction. The target was met. Test R² was 0.85809. A checkout estimate was off by 4.15 minutes on average in absolute terms.

The signed residual is actual minus predicted, so a positive error means a later arrival than quoted. Its test mean was +0.00854 minutes and its sample standard deviation was 5.55725 minutes.

### City

| Group     |   Orders |    RMSE |     Bias |   Residual SD |
|:----------|---------:|--------:|---------:|--------------:|
| Bengaluru |      518 | 5.35440 | -0.06216 |       5.35921 |
| Delhi     |      450 | 5.41815 |  0.13950 |       5.42238 |
| Hyderabad |      426 | 5.37946 |  0.09819 |       5.38489 |
| Mumbai    |      525 | 5.37072 |  0.20501 |       5.37193 |
| Pune      |      473 | 6.22160 | -0.33742 |       6.21902 |

### Distance

Short covers up to 3 km, medium covers over 3 through 7 km, and long covers over 7 km. Grouping uses observed distance before imputation.

| Group            |   Orders |     RMSE |     Bias |   Residual SD |
|:-----------------|---------:|---------:|---------:|--------------:|
| short            |      950 |  4.35985 |  0.09314 |       4.36115 |
| medium           |     1021 |  4.92380 | -0.11270 |       4.92493 |
| long             |      330 |  6.27951 |  0.16467 |       6.28689 |
| distance missing |       91 | 14.07124 | -0.08047 |      14.14897 |

Residual spread increased from short to medium to long. Wider errors call for wider arrival windows. The least reliable distance group was distance missing with RMSE 14.07 minutes, so I would ask the customer to confirm their location before giving a precise ETA. The random split tests the same synthetic period and cannot establish performance after a change in dispatch or kitchen operations.

## Saved model

The saved pipeline `models/eta_pipeline.joblib` is 2,822 bytes. Its SHA-256 is `fec91cf402740cbfb9d53b641c67210a58b92126095797a38c94b3fda1e57a63`. Reloading reproduced the first five test predictions. Never load a model file from an untrusted source because deserialisation can run arbitrary code.

The validation fraction within ten minutes of the observed delivery time was 94.305%. The API logs this aggregate reliability measure for ETA requests. It does not give an individual order's probability of arriving within that window.
