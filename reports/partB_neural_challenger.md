# Cancellation risk · neural challenger

The stratified split (seed 42) gives 7,654 fitting and 1,914 validation orders. The feature and preprocessing steps are frozen from Stage 2. Their unsupervised statistics therefore include the validation inputs, but no test orders.

## Architecture and training

The 35 inputs feed layers of 64 and 32 units, each with batch normalisation before ReLU. A single linear output gives the logit. Linear weights use He initialisation.

Linear weights and biases plus batch norm scale and shift give (35 + 1) × 64 + (64 + 1) × 32 + 33 + 2 × (64 + 32) = 4,609. PyTorch counted 4,609 trainable parameters. The equality assertion passed.

Adam minimises weighted binary cross-entropy with logits in shuffled batches of 256. The positive weight is 7153/501 = 14.27744. ReduceLROnPlateau halves the learning rate after three unimproved validation scores. PR-AUC uses average precision. The table shows the learning rate used during each epoch.

| Epoch | Training loss | Validation PR-AUC | Learning rate |
|---:|---:|---:|---:|
| 1 | 1.210877 | 0.235899 | 0.002 |
| 2 | 1.069464 | 0.254584 | 0.002 |
| 3 | 1.021145 | 0.270351 | 0.002 |
| 4 | 0.981492 | 0.276853 | 0.002 |
| 5 | 0.953764 | 0.274533 | 0.002 |
| 6 | 0.926157 | 0.279337 | 0.002 |
| 7 | 0.896737 | 0.269979 | 0.002 |
| 8 | 0.875461 | 0.275358 | 0.002 |
| 9 | 0.857700 | 0.260075 | 0.002 |
| 10 | 0.822870 | 0.249084 | 0.001 |
| 11 | 0.804006 | 0.262531 | 0.001 |
| 12 | 0.794988 | 0.254669 | 0.001 |
| 13 | 0.771502 | 0.252494 | 0.0005 |
| 14 | 0.770655 | 0.254967 | 0.0005 |

Epoch 6 had the highest validation PR-AUC. Training stopped at epoch 14 after eight epochs without an improvement. Reloading the best weights in a new network changed validation logits by at most 0 (assertion passed at 1e-6).

## Held-out comparison

Each model uses its own minimum-cost threshold from 0.05 through 0.95 in steps of 0.01. A score at or above the threshold triggers a flag. Costs are INR 120 per missed cancellation and INR 15 per false alarm. Stage 2 uses out-of-fold scores. The network uses the validation set, choosing 0.60 at INR 5,242.95 per 1,000. The weighted network scores should not be read as calibrated probabilities.

Both rows cover the same 2,392 test orders.

| Model | Threshold | PR-AUC | Recall | Precision | INR per 1,000 |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.59 | 0.34276 | 0.59873 | 0.21810 | 5,273.83 |
| PyTorch MLP | 0.60 | 0.29717 | 0.52866 | 0.21282 | 5,637.54 |

## Serving recommendation

Serve XGBoost. It catches about 60% of cancellations against 53% for the network at their respective operating points. Its higher PR-AUC also indicates better ranking across thresholds. It saves about INR 364 per 1,000 orders under the assumed costs, and SHAP lets a support lead inspect the contribution of distance, payment and rider workload. Reassess that choice if the cost of contacting customers changes. Neither score justifies automatically cancelling an order.
