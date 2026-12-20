## API and deployment

FastAPI loads both pipelines at startup. The first transformation carries the restaurant counts from training. Request validation rejects missing weather and invalid counts. The offline models can still impute incomplete historical orders. The API exposes a health check, model metadata, delivery estimates, risk flags and policy support. See docs/verification_log.md for the actual requests, error checks and timings.

## Release checks

Reject a release if a training feature is constant, its dimension changes, a transformed value is missing, the target is malformed or a model misses the quality or output checks. The configurable 5% minority floor allows a naturally rare cancellation rate near 6.5% and can still catch an unexpected loss of labels. A deliberately constant item count tests the rejection path.

## Monitoring

Each worker tracks request and error counts, the flagged fraction among the last 100 successful cancellation requests, and latency percentiles from up to 10,000 calls. Middleware time includes validation and inference but excludes network transit. P99 reveals the slow requests hidden by the average. Logs retain only outcomes and operational metadata. ETA confidence is the validation fraction within ten minutes, shared by all requests. Classification confidence is the model score assigned to the selected class and is uncalibrated. Support decisions and invalid submissions have no numerical confidence. The sequential test does not estimate capacity under concurrent load.

### Reading the logs

The risk score helps rank orders for follow-up. The calibration table in `reports/partB_calibration.md` shows why a score of 0.65 should never be described to a customer as a 65% chance of cancellation. Among 181 orders scoring from 0.60 to below 0.70, only 12.15% were cancelled. The logged confidence for an unflagged order is one minus the score and inherits the same limitation.

A single worker serialises local language generation to bound memory use. The metrics lock protects log writes, counters and rolling samples. Each snapshot copies the latency window before computing percentiles, so a percentile calculation cannot delay updates while holding that lock. Error records omit predictions and confidence. A policy refusal with HTTP 200 is a completed support decision.

Run the 200-call benchmark in isolation so other traffic cannot append unrelated entries to the log during verification. It alternates ETA and cancellation calls, checks every record against its API response and recomputes all three percentiles from the log. The separate four-thread test mixes valid predictions and invalid inputs to check accounting. A temporary log keeps synthetic gauge tests out of the benchmark. For multiple workers, aggregate metrics and log streams centrally before interpreting them as service-wide totals.
