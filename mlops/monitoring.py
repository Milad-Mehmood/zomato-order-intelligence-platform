"""Small, process-local service metrics. Log only explicitly allowed fields."""
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
import numpy as np

LOG = Path('logs/predictions.jsonl')


class Metrics:
    def __init__(self, log_path=LOG):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.flagged = deque(maxlen=100)
        self.latencies = deque(maxlen=10000)
        self.total = self.errors = 0

    def record(self, endpoint, version, result, confidence, elapsed, error=False):
        if error:
            result = confidence = None
        elif endpoint == '/predict/cancel-risk':
            result = {key: result[key] for key in ('probability', 'flag')}
        elif endpoint == '/support/ask':
            if result not in ('answered', 'refused'):
                raise ValueError("Invalid support outcome")
        elif endpoint == '/predict/eta':
            result = float(result)
        else:
            raise ValueError("Unknown endpoint")
        event = dict(timestamp=datetime.now(timezone.utc).isoformat(),
                     model_version=version, endpoint=endpoint, prediction=result,
                     confidence=confidence, latency_ms=round(elapsed, 4), error=error)
        line = json.dumps(event, allow_nan=False) + '\n'
        with self.lock:
            with self.log_path.open('a', encoding='utf8') as stream:
                stream.write(line)
            self.total += 1
            self.errors += int(error)
            self.latencies.append(elapsed)
            if endpoint == '/predict/cancel-risk' and not error:
                self.flagged.append(result['flag'])

    def snapshot(self):
        with self.lock:
            samples = tuple(self.latencies)
            result = dict(requests=self.total, errors=self.errors,
                          flagged_share=np.mean(self.flagged).item() if self.flagged else None)
        # Compute percentiles on a consistent copy without blocking new records.
        result['latency_ms'] = np.percentile(samples, [50, 95, 99]).tolist() if samples else []
        return result
