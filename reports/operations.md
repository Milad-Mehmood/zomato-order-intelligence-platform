## API and deployment

FastAPI loads both pipelines at startup. The first transformation carries the restaurant counts from training. Request validation rejects missing weather and invalid counts. The offline models can still impute incomplete historical orders. The API exposes a health check, model metadata, delivery estimates, risk flags and policy support. See docs/verification_log.md for the actual requests, error checks and timings.

## Release checks

Reject a release if a training feature is constant, its dimension changes, a transformed value is missing, the target is malformed or a model misses the quality or output checks. The configurable 5% minority floor allows a naturally rare cancellation rate near 6.5% and can still catch an unexpected loss of labels. A deliberately constant item count tests the rejection path.

## Monitoring

Each worker tracks request and error counts, the flagged fraction among the last 100 successful cancellation requests, and latency percentiles from up to 10,000 calls. Middleware time includes validation and inference but excludes network transit. P99 reveals the slow requests hidden by the average. Logs retain only outcomes and operational metadata. ETA confidence is the validation fraction within ten minutes, shared by all requests. Classification confidence is the model score assigned to the selected class and is uncalibrated. Support decisions and invalid submissions have no numerical confidence. The sequential test does not estimate capacity under concurrent load.
