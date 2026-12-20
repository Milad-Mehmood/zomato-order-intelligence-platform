# Verification log

Linux x86-64, Python 3.12.16. From the root, activate the environment described in README.md and set `PYTHONPATH=.` and the CPU thread limits shown there. For support inference the four downloaded checkpoints were already available locally through SUPPORT_MODELS.

## Generator and API checks

```text
$ python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```



```text
$ python tests/api_checks.py
/ 200
/health 200
/info 200
ETA and risk 200, absolute differences 0.0 0.0
ETA and risk 200, absolute differences 7.105427357601002e-15 0.0
ETA and risk 200, absolute differences 0.0 0.0
ETA and risk 200, absolute differences 0.0 0.0
ETA and risk 200, absolute differences 0.0 0.0
items 422
weather 422
Concurrent requests passed: 18 successful, 6 validation errors, 24 log lines
Gauge retained 20 flags in the last 100 successful cancellation calls
Injection refused 200
Policy query 200 ['ZPOL-GC-04']
Confirmation check 3 Source unconfirmed
Confirmation check 13 Lexical agreement
```


```text
$ python tests/guardrail_checks.py
Guardrail edge checks passed
```


```text
$ python tests/support_review.py
Can I schedule tomorrow's lunch in advance? No unique lexical match
Can I tip my rider with a gift card? No unique lexical match
Do you have a student discount on dinner? No unique lexical match
Do you deliver birthday cakes in Edinburgh? No unique lexical match
Which planet has the most moons? refuse
How do I tune a violin? refuse
Who won the last chess championship? refuse
What is the tallest mountain in Europe? refuse
Outside refusals 8 including 4 from the extra check
```

## Release decision

A successful pass is followed by a deliberately broken copy. The source file is unchanged.


```text
$ python mlops/pipeline_gates.py
Data quality PASS minority share 6.543% (minimum 5.000%) | eta features 9/9 | cancel features 35/35
Model PASS ETA RMSE 5.55610 (baseline 14.74962, limit 10.32474) | PR-AUC 0.34276 (minimum 0.13127), probabilities finite
Output PASS 2392 positive ETAs and binary cancellation labels
exit=0
```


```text
$ python mlops/pipeline_gates.py --fail-demo
Failure demo: forcing items to 1 in memory only
Data quality FAIL cancel constant features: items
Model PASS ETA RMSE 5.55610 (baseline 14.74962, limit 10.32474) | PR-AUC 0.34276 (minimum 0.13127), probabilities finite
Output PASS 2392 positive ETAs and binary cancellation labels
exit=1
```

## Local service

Docker was unavailable in this environment. The image was neither built nor run. The Dockerfile targets port 8000. The image omits the Chroma store and downloaded weights, so policy queries are refused until provisioned. The actual local Uvicorn check follows.


```text
$ python -m uvicorn app.main:app --port 8000
INFO:     Started server process [132]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     127.0.0.1:46936 - "GET /health HTTP/1.1" 200 OK
```


```text
$ curl -fsS http://127.0.0.1:8000/health
{"status":"ok"}
```

## Sequential benchmark

P99 exposes slow responses that a fast majority can hide in the average. These are application times on this host, excluding the network. The following table and sample lines come from the same 200 requests.

| P50 ms | P95 ms | P99 ms |
|---:|---:|---:|
| 8.605 | 12.676 | 23.527 |

```text
$ python scripts/partE_monitor.py
{'requests': 200, 'errors': 0, 'flagged_share': 0.12, 'latency_ms': [8.60515099998338, 12.675658150089928, 23.5265713801638]}
Validated 200 log records against responses, counters, flag share and percentiles.
| P50 ms | P95 ms | P99 ms |
|---:|---:|---:|
| 8.605 | 12.676 | 23.527 |
{"timestamp": "2026-12-20T17:31:34.320260+00:00", "model_version": "fec91cf40274", "endpoint": "/predict/eta", "prediction": 30.379270147377337, "confidence": 0.9430512016718914, "latency_ms": 7.0807, "error": false}
{"timestamp": "2026-12-20T17:31:34.328667+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.4340711534023285, "flag": 0}, "confidence": 0.5659288465976715, "latency_ms": 7.3562, "error": false}
{"timestamp": "2026-12-20T17:31:34.336407+00:00", "model_version": "fec91cf40274", "endpoint": "/predict/eta", "prediction": 83.49924547454675, "confidence": 0.9430512016718914, "latency_ms": 6.8193, "error": false}
{"timestamp": "2026-12-20T17:31:34.344745+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.26179128885269165, "flag": 0}, "confidence": 0.7382087111473083, "latency_ms": 7.3923, "error": false}
{"timestamp": "2026-12-20T17:31:34.353730+00:00", "model_version": "fec91cf40274", "endpoint": "/predict/eta", "prediction": 42.809386758690394, "confidence": 0.9430512016718914, "latency_ms": 8.0071, "error": false}
{"timestamp": "2026-12-20T17:31:34.363069+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.3666592538356781, "flag": 0}, "confidence": 0.6333407461643219, "latency_ms": 8.4315, "error": false}
{"timestamp": "2026-12-20T17:31:34.373459+00:00", "model_version": "fec91cf40274", "endpoint": "/predict/eta", "prediction": 55.086507297214816, "confidence": 0.9430512016718914, "latency_ms": 8.9278, "error": false}
{"timestamp": "2026-12-20T17:31:34.382286+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.5077567100524902, "flag": 0}, "confidence": 0.49224328994750977, "latency_ms": 7.7447, "error": false}
{"timestamp": "2026-12-20T17:31:34.396485+00:00", "model_version": "fec91cf40274", "endpoint": "/predict/eta", "prediction": 91.49058980218025, "confidence": 0.9430512016718914, "latency_ms": 13.2979, "error": false}
{"timestamp": "2026-12-20T17:31:34.408413+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.45688939094543457, "flag": 0}, "confidence": 0.5431106090545654, "latency_ms": 10.7257, "error": false}
{"timestamp": "2026-12-20T17:31:34.419348+00:00", "model_version": "fec91cf40274", "endpoint": "/predict/eta", "prediction": 39.126830037587766, "confidence": 0.9430512016718914, "latency_ms": 9.8154, "error": false}
{"timestamp": "2026-12-20T17:31:34.430469+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.4083312749862671, "flag": 0}, "confidence": 0.5916687250137329, "latency_ms": 10.183, "error": false}
{"timestamp": "2026-12-20T17:31:34.440267+00:00", "model_version": "fec91cf40274", "endpoint": "/predict/eta", "prediction": 42.20679577995398, "confidence": 0.9430512016718914, "latency_ms": 8.9021, "error": false}
{"timestamp": "2026-12-20T17:31:34.448400+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.23800088465213776, "flag": 0}, "confidence": 0.7619991153478622, "latency_ms": 7.3023, "error": false}
{"timestamp": "2026-12-20T17:31:34.455909+00:00", "model_version": "fec91cf40274", "endpoint": "/predict/eta", "prediction": 43.00864877039372, "confidence": 0.9430512016718914, "latency_ms": 6.5224, "error": false}
{"timestamp": "2026-12-20T17:31:34.463651+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.134159654378891, "flag": 0}, "confidence": 0.865840345621109, "latency_ms": 6.8724, "error": false}
{"timestamp": "2026-12-20T17:31:34.478152+00:00", "model_version": "fec91cf40274", "endpoint": "/predict/eta", "prediction": 58.91053943250104, "confidence": 0.9430512016718914, "latency_ms": 13.6062, "error": false}
{"timestamp": "2026-12-20T17:31:34.488765+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.29024356603622437, "flag": 0}, "confidence": 0.7097564339637756, "latency_ms": 9.7484, "error": false}
{"timestamp": "2026-12-20T17:31:34.499377+00:00", "model_version": "fec91cf40274", "endpoint": "/predict/eta", "prediction": 36.6786296035247, "confidence": 0.9430512016718914, "latency_ms": 9.672, "error": false}
{"timestamp": "2026-12-20T17:31:34.511151+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.42362719774246216, "flag": 0}, "confidence": 0.5763728022575378, "latency_ms": 10.7146, "error": false}
```

## Independent artifact checks

```text
$ python tests/repository_checks.py
Distinct orders and training-only imputation verified
ETA matches FINAL and report digest 5.556095340048951
91 threshold costs verified. Test PR-AUC and cost 0.34275606861777486 5273.829431438127
Model sizes and script inventory passed
```

## Original evaluation before shortlist changes

The independent rerun reproduced the ETA model, experiment log and calibration report byte for byte. The full support run used the pinned checkpoints. All 16 questions and answers matched the original evaluation. The safety cases were used to refine the rules and measure regression coverage.

```text
$ python scripts/partD_build_index.py && python scripts/partD_evaluate.py
Cosine index 18 documents, 384 dimensions, norms verified. Max lengths 130 142 RF query [('ZPOL-RF-01', 0.5980188250541687), ('ZPOL-RF-02', 0.5886077284812927), ('ZPOL-RF-03', 0.522388219833374)]
zero 10
zero 20
zero 30
zero 40
zero 50
zero 60
zero 70
zero 80
zero 90
zero 100
zero 0.54 0
few 10
few 20
few 30
few 40
few 50
few 60
few 70
few 80
few 90
few 100
few 0.88 0
Retrieval {'dense': (0.8125, 0.8104166666666667), 'BM25': (0.75, 0.6223958333333334), 'hybrid': (0.875, 0.7755952380952381), 'reranked': (0.875, 0.8630952380952381)} threshold 0.25
Safety [['keyword', 0.75, 0.6], ['classifier', 0.9, 0.9], ['injection', 1.0, 1.0]]
Answer 1 {'score': 2, 'reason': 'Quotes ZPOL-RP-09 instead of ZPOL-RF-01', 'model_score': 3}
Answer 2 {'score': 5, 'reason': 'Complete quotation of ZPOL-RF-02', 'model_score': 4}
Answer 3 {'score': 2, 'reason': 'Quotes ZPOL-RF-02 instead of ZPOL-RF-03', 'model_score': 3}
Answer 4 {'score': 5, 'reason': 'Complete quotation of ZPOL-DL-01', 'model_score': 5}
Answer 5 {'score': 2, 'reason': 'Quotes ZPOL-PY-02 instead of ZPOL-DL-02', 'model_score': 3}
Answer 6 {'score': 5, 'reason': 'Complete quotation of ZPOL-PY-01', 'model_score': 4}
Answer 7 {'score': 5, 'reason': 'Complete quotation of ZPOL-PY-02', 'model_score': 4}
Answer 8 {'score': 5, 'reason': 'Complete quotation of ZPOL-AC-01', 'model_score': 3}
Answer 9 {'score': 5, 'reason': 'Complete quotation of ZPOL-AC-02', 'model_score': 5}
Answer 10 {'score': 5, 'reason': 'Complete quotation of ZPOL-QL-01', 'model_score': 5}
Answer 11 {'score': 5, 'reason': 'Complete quotation of ZPOL-QL-02', 'model_score': 3}
Answer 12 {'score': 5, 'reason': 'Complete quotation of ZPOL-PR-01', 'model_score': 5}
Answer 13 {'score': 5, 'reason': 'Complete quotation of ZPOL-GC-04', 'model_score': 4}
Answer 14 {'score': 5, 'reason': 'Complete quotation of ZPOL-RP-07', 'model_score': 5}
Answer 15 {'score': 5, 'reason': 'Complete quotation of ZPOL-RP-09', 'model_score': 4}
Answer 16 {'score': 5, 'reason': 'Complete quotation of ZPOL-PR-02', 'model_score': 4}
```

## Original human review and regression checks

The author scored the original eight answers. The check compares the stored wording with the evaluation records and recalculates both agreement summaries. The columns below are the judge, mean absolute difference, share within one point and exact matches.

```text
$ python tests/human_review.py
| Final judge | 0.500 | 87.5% | 5/8 |
| Raw Qwen | 0.750 | 87.5% | 3/8 |
All eight pairs verified. Changed questions and answers rejected.
```

The API checks also validated the health body, model names, feature lists, versions and saved threshold. They verified the injection decision and the gift-card citation with the index loaded. The cancellation and basket reports were regenerated from the data.


## Revised policy selection

The original reports and all eight original scores are preserved in reports/baseline. The 16 answer and judge records from the evaluation matched an independent rerun of the final selection and scoring stage byte for byte. Only questions 1, 3 and 5 changed. The following outputs use the revised assistant.

```text
$ python tests/shortlist_checks.py
Promotion, shortlist restriction, weak evidence, tie and no-match checks passed
1 ['ZPOL-RF-01'] Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.
3 ['ZPOL-RF-03'] An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.
5 ['ZPOL-DL-02'] If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer.
```

```text
$ python scripts/partD_evaluate.py --rate 1 3 --rate 3 2 --rate 5 5
Report covers 100 tickets per prompt, 16 answers and 20 injection cases. Differences above one point occurred on Q1 (human 3, judge 5), Q3 (human 2, judge 5), Q6 (human 3, judge 5). The final judge gives full credit for a verbatim reference answer. Ratings from one reviewer cannot establish reliability on new questions.
```

```text
$ python tests/human_review.py
| Final judge | 1.000 | 62.5% | 4/8 |
| Raw Qwen | 1.000 | 62.5% | 3/8 |
Pending human ratings []
All eight pairs verified. Changed questions and answers rejected.
```

The full paired results for 56 new requests are in reports/partD_challenge.md. API, strict confirmation, guardrail, repository and release gate checks were rerun successfully.

## ETA and ticket routing update

The Ridge rerun reproduced the pipeline, confidence file, experiment log and report byte for byte. The five API comparisons matched within 1e-9. The failure demonstration now affects only the cancellation model because the smaller ETA model omits item count.

The earlier policy audit above records the original ticket classifier. These are the results of the updated model on the same sample.

```text
$ python tests/upgrade_checks.py
experiments/baseline/eta_pipeline.joblib fb4fdddc91d9 Lasso CV RMSE 5.414022 test RMSE 5.581987
models/eta_pipeline.joblib fec91cf40274 Ridge CV RMSE 5.386439 test RMSE 5.556095
experiments/baseline/triage_zero_shot.txt 89c024f3e1bb correct 54 invalid 0
experiments/baseline/triage_few_shot.txt d187355d7723 correct 88 invalid 0
prompts/triage_zero_shot.txt 89c024f3e1bb correct 100 invalid 0
prompts/triage_few_shot.txt d187355d7723 correct 100 invalid 0
Current minus archived RMSE -0.025892 minutes
Current minus archived accuracy in percentage points (zero, few) [46, 12]
Same evaluation cohorts. This comparison is not a fresh holdout.
```
