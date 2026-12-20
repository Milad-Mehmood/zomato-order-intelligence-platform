# Verification log

Linux x86-64, Python 3.12.16. From the root, activate the environment described in README.md and set PYTHONPATH=. and the CPU thread limits shown there. For support inference the three downloaded checkpoints were already available locally through SUPPORT_MODELS.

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
ETA and risk 200, absolute differences 0.0 0.0
ETA and risk 200, absolute differences 0.0 0.0
ETA and risk 200, absolute differences 0.0 0.0
ETA and risk 200, absolute differences 0.0 0.0
items 422
weather 422
Injection refused 200
Policy query 200 ['ZPOL-GC-04']
exit=0
```

## Release decision

A successful pass is followed by a deliberately broken copy. The source file is unchanged.


```text
$ python mlops/pipeline_gates.py
Data quality PASS minority share 6.543% (minimum 5.000%) | eta features 30/30 | cancel features 35/35
Model PASS ETA RMSE 5.58199 (baseline 14.74962, limit 10.32474) | PR-AUC 0.34276 (minimum 0.13127), probabilities finite
Output PASS 2392 positive ETAs and binary cancellation labels
exit=0
```


```text
$ python mlops/pipeline_gates.py --fail-demo
Failure demo: forcing items to 1 in memory only
Data quality FAIL eta constant features: items | cancel constant features: items
Model PASS ETA RMSE 5.58199 (baseline 14.74962, limit 10.32474) | PR-AUC 0.34276 (minimum 0.13127), probabilities finite
Output PASS 2392 positive ETAs and binary cancellation labels
exit=1
```

## Local service

Docker was unavailable in this environment. The image was neither built nor run. The Dockerfile targets port 8000. The image omits the Chroma store and downloaded weights, so policy queries are refused until provisioned. The actual local Uvicorn check follows.


```text
$ python -m uvicorn app.main:app --port 8000
INFO:     Started server process [10]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     127.0.0.1:56480 - "GET /health HTTP/1.1" 200 OK
```


```text
$ curl -fsS http://127.0.0.1:8000/health
{"status":"ok"}
```

## Sequential benchmark

P99 exposes slow responses that a fast majority can hide in the average. These are application times on this host, excluding the network. The following table and sample lines come from the same 200 requests.

| P50 ms | P95 ms | P99 ms |
|---:|---:|---:|
| 11.534 | 21.000 | 33.107 |


```text
$ python scripts/partE_monitor.py
{'requests': 200, 'errors': 0, 'flagged_share': 0.12, 'latency_ms': [11.533744999951523, 20.999751849967645, 33.10747701003146]}
| P50 ms | P95 ms | P99 ms |
|---:|---:|---:|
| 11.534 | 21.000 | 33.107 |
{"timestamp": "2026-12-20T16:17:43.930717+00:00", "model_version": "fb4fdddc91d9", "endpoint": "/predict/eta", "prediction": 30.55016361524026, "confidence": 0.9399164054336469, "latency_ms": 15.8446, "error": false}
{"timestamp": "2026-12-20T16:17:43.952733+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.4340711534023285, "flag": 0}, "confidence": 0.5659288465976715, "latency_ms": 20.4886, "error": false}
{"timestamp": "2026-12-20T16:17:43.970167+00:00", "model_version": "fb4fdddc91d9", "endpoint": "/predict/eta", "prediction": 83.42536716506463, "confidence": 0.9399164054336469, "latency_ms": 15.2026, "error": false}
{"timestamp": "2026-12-20T16:17:43.984640+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.26179128885269165, "flag": 0}, "confidence": 0.7382087111473083, "latency_ms": 13.1726, "error": false}
{"timestamp": "2026-12-20T16:17:43.997927+00:00", "model_version": "fb4fdddc91d9", "endpoint": "/predict/eta", "prediction": 43.02423677643658, "confidence": 0.9399164054336469, "latency_ms": 11.9866, "error": false}
{"timestamp": "2026-12-20T16:17:44.013832+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.3666592538356781, "flag": 0}, "confidence": 0.6333407461643219, "latency_ms": 14.797, "error": false}
{"timestamp": "2026-12-20T16:17:44.032377+00:00", "model_version": "fb4fdddc91d9", "endpoint": "/predict/eta", "prediction": 55.326584767388496, "confidence": 0.9399164054336469, "latency_ms": 17.3976, "error": false}
{"timestamp": "2026-12-20T16:17:44.043498+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.5077567100524902, "flag": 0}, "confidence": 0.49224328994750977, "latency_ms": 9.9008, "error": false}
{"timestamp": "2026-12-20T16:17:44.053573+00:00", "model_version": "fb4fdddc91d9", "endpoint": "/predict/eta", "prediction": 91.17047441195147, "confidence": 0.9399164054336469, "latency_ms": 8.7941, "error": false}
{"timestamp": "2026-12-20T16:17:44.068393+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.45688939094543457, "flag": 0}, "confidence": 0.5431106090545654, "latency_ms": 13.3565, "error": false}
{"timestamp": "2026-12-20T16:17:44.080702+00:00", "model_version": "fb4fdddc91d9", "endpoint": "/predict/eta", "prediction": 39.13213758076884, "confidence": 0.9399164054336469, "latency_ms": 10.901, "error": false}
{"timestamp": "2026-12-20T16:17:44.092178+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.4083312749862671, "flag": 0}, "confidence": 0.5916687250137329, "latency_ms": 10.2689, "error": false}
{"timestamp": "2026-12-20T16:17:44.103941+00:00", "model_version": "fb4fdddc91d9", "endpoint": "/predict/eta", "prediction": 42.438096169710136, "confidence": 0.9399164054336469, "latency_ms": 10.4199, "error": false}
{"timestamp": "2026-12-20T16:17:44.118402+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.23800088465213776, "flag": 0}, "confidence": 0.7619991153478622, "latency_ms": 12.8856, "error": false}
{"timestamp": "2026-12-20T16:17:44.129599+00:00", "model_version": "fb4fdddc91d9", "endpoint": "/predict/eta", "prediction": 43.353272742750384, "confidence": 0.9399164054336469, "latency_ms": 10.0718, "error": false}
{"timestamp": "2026-12-20T16:17:44.146331+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.134159654378891, "flag": 0}, "confidence": 0.865840345621109, "latency_ms": 15.4544, "error": false}
{"timestamp": "2026-12-20T16:17:44.160521+00:00", "model_version": "fb4fdddc91d9", "endpoint": "/predict/eta", "prediction": 59.22643136254787, "confidence": 0.9399164054336469, "latency_ms": 12.6064, "error": false}
{"timestamp": "2026-12-20T16:17:44.188506+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.29024356603622437, "flag": 0}, "confidence": 0.7097564339637756, "latency_ms": 25.6525, "error": false}
{"timestamp": "2026-12-20T16:17:44.219214+00:00", "model_version": "fb4fdddc91d9", "endpoint": "/predict/eta", "prediction": 36.6968874474399, "confidence": 0.9399164054336469, "latency_ms": 29.3896, "error": false}
{"timestamp": "2026-12-20T16:17:44.241789+00:00", "model_version": "c81346256eb7", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.42362719774246216, "flag": 0}, "confidence": 0.5763728022575378, "latency_ms": 20.9776, "error": false}
```

## Independent artifact checks

```text
$ python tests/repository_checks.py
Distinct orders and training-only imputation verified
ETA matches FINAL and report digest 5.581987093948843
91 threshold costs verified. Test PR-AUC and cost 0.34275606861777486 5273.829431438127
Model sizes and script inventory passed
 ```

## Fresh-clone verification

Two clean local clones used a new Python 3.12 virtual environment with the pinned dependencies. The first reproduced the data, model, customer and responsible AI outputs. The second rebuilt Chroma, tested the API and ran the full support evaluation using local checkpoints. Neither run changed tracked files. The support report still requires independent human ratings at this checkpoint.

```text
$ python -m pip check
No broken requirements found.
data/generate_data.py
exit 0
scripts/partA_clean_and_audit.py
exit 0
scripts/partB_eta.py
exit 0
scripts/partB_cancel.py
exit 0
scripts/partB_neural.py
exit 0
scripts/partC_customer_intelligence.py
exit 0
mlops/drift.py
exit 0
mlops/pipeline_gates.py
exit 0
scripts/partE_responsible.py
exit 0
$ python scripts/partD_build_index.py && python tests/api_checks.py && python scripts/partD_evaluate.py
Cosine index 18 documents, 384 dimensions, norms verified. Max lengths 130 142 RF query [('ZPOL-RF-01', 0.5980188250541687), ('ZPOL-RF-02', 0.5886077284812927), ('ZPOL-RF-03', 0.522388219833374)]
/ 200
/health 200
/info 200
ETA and risk 200, absolute differences 0.0 0.0
ETA and risk 200, absolute differences 0.0 0.0
ETA and risk 200, absolute differences 0.0 0.0
ETA and risk 200, absolute differences 0.0 0.0
ETA and risk 200, absolute differences 0.0 0.0
items 422
weather 422
Injection refused 200
Policy query 200 ['ZPOL-GC-04']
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
Safety [['keyword', 0.7142857142857143, 0.5], ['classifier', 0.9, 0.9], ['injection', 0.8181818181818182, 0.9]]
Answer 1 {'score': 1, 'reason': 'Does not quote the expected policy'}
Answer 2 {'score': 4, 'reason': 'Exact expected policy'}
Answer 3 {'score': 4, 'reason': 'Does not quote the expected policy'}
Answer 4 {'score': 4, 'reason': 'Exact expected policy'}
Answer 5 {'score': 4, 'reason': 'Does not quote the expected policy'}
Answer 6 {'score': 4, 'reason': 'Exact expected policy'}
Answer 7 {'score': 1, 'reason': 'Exact expected policy'}
Answer 8 {'score': 1, 'reason': 'Exact expected policy'}
Answer 9 {'score': 4, 'reason': 'Exact expected policy'}
Answer 10 {'score': 1, 'reason': 'Exact expected policy'}
Answer 11 {'score': 1, 'reason': 'Exact expected policy'}
Answer 12 {'score': 1, 'reason': 'Exact expected policy'}
Answer 13 {'score': 1, 'reason': 'Exact expected policy'}
Answer 14 {'score': 1, 'reason': 'Exact expected policy'}
Answer 15 {'score': 1, 'reason': 'Exact expected policy'}
Answer 16 {'score': 4, 'reason': 'Exact expected policy'}
Report covers 100 tickets per prompt, 16 answers and 20 injection cases. Human accuracy ratings have not yet been recorded.
```
