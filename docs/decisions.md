# Engineering decisions and operational risks

## Estimate preparation time from the restaurant record

**Context.** The final kitchen preparation duration appears in historical orders but is unknown when a customer checks out.

**Decision.** Use the restaurant's average preparation time. Include rider load only under the assumption that dispatch provides the live queue at scoring time.

**Consequence.** An unexpected kitchen backlog can still cause an underestimate. If dispatch cannot provide the queue, refit both pipelines without rider load before release.

## Keep feature construction inside each saved pipeline

**Context.** Recalculating restaurant frequency on a one-order request would make every restaurant look equally busy.

**Decision.** Save the training counts with the feature transformer and keep preprocessing inside each estimator pipeline. Use the same restaurant lookup snapshot during training and serving.

**Consequence.** New restaurants receive zero historical orders until retraining. Package the matching restaurant table with each version to avoid changes to the lookup.

## Set the contact threshold from training predictions

**Context.** Failing to flag a cancellation is more expensive than confirming a completed order. Class weighting can also distort probability calibration.

**Decision.** Rank candidates by cross-validated average precision. Minimise the specified error cost using out-of-fold scores from the chosen model. Freeze both the threshold and model before scoring held-out orders.

**Consequence.** Operations can estimate the contact workload independently of threshold selection. Revisit the threshold if staffing prices, cancellation rates or contact success change.

## Limit retained customer data

**Context.** Ticket text may contain personal details. Order identifiers would allow long-term tracking.

**Decision.** Keep raw requests, identifiers and persistent customer tokens out of prediction logs. Restrict access even to timestamped numerical results.

**Consequence.** Aggregate monitoring remains possible. Investigating an individual case may require a separate authorised support workflow.

## Risk register

| Risk | Warning sign | Response | Owner |
| --- | --- | --- | --- |
| ETA errors on long journeys | Long-distance errors rise while overall error stays stable | Inspect missing distances and review delivery windows | Dispatch lead |
| Excessive customer outreach | False alerts or repeat contacts increase | Pause automated follow-up and review the threshold | Support lead |
| Unequal treatment | City recall gaps persist as the positive counts grow | Audit label quality and trial reweighting on fresh validation data | Model owner |
| Incorrect support advice | Retrieved policy is unrelated or outdated | Check document version and route uncertain answers to support | Policy owner |
| Exposed personal details | Raw customer text appears in logs | Disable the affected logging path, restrict access and investigate | Service owner |
