"""Benchmark 200 sequential valid calls through a fresh application instance."""
import json
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import LOG
from src.features import RAW_FEATURES


def main():
    orders = pd.read_csv('data/test.csv')[RAW_FEATURES].dropna().sample(200, random_state=42)
    offset = LOG.stat().st_size if LOG.exists() else 0
    responses = []
    with TestClient(app) as client:
        for i, order in enumerate(orders.to_dict('records')):
            path = '/predict/eta' if i % 2 == 0 else '/predict/cancel-risk'
            response = client.post(path, json=order)
            assert response.status_code == 200
            responses.append((path, response.json()))
        stats = app.state.metrics.snapshot()
        eta_confidence = app.state.eta_confidence

    # Use only this run. No deletion of historic logs.
    with LOG.open('rb') as stream:
        stream.seek(offset)
        lines = stream.read().decode('utf8').splitlines()
    assert len(lines) == stats['requests'] == 200 and stats['errors'] == 0
    flags, times = [], []
    for line, (path, response) in zip(lines, responses, strict=True):
        event = json.loads(line)
        assert set(event) == {'timestamp', 'model_version', 'endpoint', 'prediction',
                              'confidence', 'latency_ms', 'error'}
        assert datetime.fromisoformat(event['timestamp']).tzinfo is not None
        assert event['endpoint'] == path and not event['error']
        assert event['model_version'] == response['model_version']
        assert event['latency_ms'] >= 0
        times.append(event['latency_ms'])
        if path == '/predict/eta':
            assert event['prediction'] == response['eta_minutes']
            confidence = eta_confidence
        else:
            p, flag = response['cancel_probability'], response['flag']
            assert event['prediction'] == {'probability': p, 'flag': flag}
            flags.append(flag)
            confidence = p if flag else 1 - p
        assert 0 <= event['confidence'] == confidence <= 1

    assert len(flags) == 100 and stats['flagged_share'] == sum(flags) / len(flags)
    # Log entries retain four decimal places, metrics retain full precision.
    np.testing.assert_allclose(stats['latency_ms'], np.percentile(times, [50, 95, 99]),
                               atol=0.000051, rtol=0)
    print(stats)
    print('Validated 200 log records against responses, counters, flag share and percentiles.')
    print('| P50 ms | P95 ms | P99 ms |')
    print('|---:|---:|---:|')
    print('|', ' | '.join(f'{v:.3f}' for v in stats['latency_ms']), '|')
    for line in lines[-20:]:
        print(line)


if __name__ == '__main__':
    main()
