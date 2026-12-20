"""Small, process-local service metrics. Log only explicitly allowed fields."""
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
import numpy as np

LOG = Path('logs/predictions.jsonl')


class Metrics:
    def __init__(self):
        self.lock = Lock()
        self.flagged = deque(maxlen=100)
        self.latencies = deque(maxlen=10000)
        self.total = self.errors = 0

    def record(self, endpoint, version, result, confidence, elapsed, error=False):
        event = dict(timestamp=datetime.now(timezone.utc).isoformat(),
                     model_version=version, endpoint=endpoint, prediction=result,
                     confidence=confidence, latency_ms=round(elapsed, 4), error=error)
        with self.lock:
            self.total += 1
            self.errors += int(error)
            self.latencies.append(elapsed)
            if endpoint == '/predict/cancel-risk' and not error:
                self.flagged.append(result['flag'])
            LOG.parent.mkdir(exist_ok=True)
            with LOG.open('a', encoding='utf8') as stream:
                stream.write(json.dumps(event, allow_nan=False) + '\n')

    def snapshot(self):
        with self.lock:
            return dict(requests=self.total, errors=self.errors,
                        flagged_share=sum(self.flagged)/len(self.flagged) if self.flagged else None,
                        latency_ms=np.percentile(self.latencies, [50, 95, 99]).tolist()
                        if self.latencies else [])
