"""Time 200 valid calls through a fresh application instance."""
import json
import pandas as pd
from fastapi.testclient import TestClient
from app.main import app
from src.features import RAW_FEATURES
from mlops.monitoring import LOG

orders = pd.read_csv('data/test.csv')[RAW_FEATURES].dropna().sample(200, random_state=42)
with TestClient(app) as client:
    for i, order in enumerate(orders.to_dict('records')):
        path = '/predict/eta' if i % 2 == 0 else '/predict/cancel-risk'
        assert client.post(path, json=order).status_code == 200
    stats = app.state.metrics.snapshot()
    assert stats['requests'] == 200 and stats['errors'] == 0
    print(stats)
    print('| P50 ms | P95 ms | P99 ms |')
    print('|---:|---:|---:|')
    print('|', ' | '.join(f'{v:.3f}' for v in stats['latency_ms']), '|')
    for line in LOG.read_text().splitlines()[-20:]:
        assert not set(json.loads(line)).intersection(RAW_FEATURES)
        print(line)
