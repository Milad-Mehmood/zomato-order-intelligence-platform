# Delivery time · Lasso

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

## Held-out metrics

| City | Orders | RMSE (min) | MAE (min) | R² |
| --- | --- | --- | --- | --- |
| Overall | 2392 | 5.5820 | 4.1506 | 0.8568 |
| Bengaluru | 518 | 5.2833 | 4.0949 | 0.8655 |
| Delhi | 450 | 5.4795 | 4.0331 | 0.8491 |
| Hyderabad | 426 | 5.4383 | 3.8787 | 0.8727 |
| Mumbai | 525 | 5.4273 | 4.0916 | 0.8600 |
| Pune | 473 | 6.2536 | 4.6339 | 0.8367 |

## Limitations and ethical considerations

Missing distances are replaced by a typical training value, which obscures
unusually long trips. The generator also assigns delivery times to cancelled
orders. In live service, audit completed orders separately. Show an uncertainty
range and check errors on long trips before presenting narrow delivery windows.
