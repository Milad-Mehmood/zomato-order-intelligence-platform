# Delivery time · Ridge

## Intended use

Estimate delivery time in minutes when the order is placed. Use as guidance
for customers. Do not use the estimate to penalise a restaurant or rider.

## Data and scope

The synthetic January–April 2026 orders cover five Indian cities.
The split stratified on cancellation with seed 42. Training used 9,568
orders and evaluation used the same 2,392 held-out orders for both pipelines.
The split is random, so users may occur on both sides and these results cannot
establish future performance.

Request fields are restaurant_id, order_ts, city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used. Restaurant metadata supplies historical
mean preparation time. The implementation assumes a current rider-load snapshot
is available when scoring. Actual preparation time and refunds are excluded.

## Model inputs

The API accepts a common order schema for both prediction endpoints. The ETA
regressor uses these transformed columns after the shared feature step.

distance_km, rider_load, avg_prep_min, peak, distance_km_missing, weather_missing, rider_load_missing, weather_heavy_rain, weather_rain

Restaurant ID supplies the historical preparation estimate. The order time
determines the peak indicator. The full design remains in the experiment log.

## Held-out metrics

| City | Orders | RMSE (min) | MAE (min) | R² |
| --- | --- | --- | --- | --- |
| Overall | 2392 | 5.5561 | 4.1462 | 0.8581 |
| Bengaluru | 518 | 5.3544 | 4.1503 | 0.8618 |
| Delhi | 450 | 5.4182 | 4.0207 | 0.8524 |
| Hyderabad | 426 | 5.3795 | 3.8477 | 0.8754 |
| Mumbai | 525 | 5.3707 | 4.0567 | 0.8629 |
| Pune | 473 | 6.2216 | 4.6294 | 0.8384 |

## Limitations and ethical considerations

Missing distances are replaced by a typical training value, which obscures
unusually long trips. The generator also assigns delivery times to cancelled
orders. In live service, audit completed orders separately. Show an uncertainty
range and check errors on long trips before presenting narrow delivery windows.
