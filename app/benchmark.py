"""Select retrieval configuration strictly by the specified benchmark."""
import json
from pathlib import Path
from statistics import mean
from app.retrieval import dense, rankings


def evaluate_retrieval():
    golden = json.loads(Path("data/golden_set.json").read_text())
    outside = json.loads(Path("data/oos_questions.json").read_text())
    scores, ranks = [], []
    for item in golden:
        q, target = item["question"], item["expected_doc_id"]
        hits = dense(q)
        scores.append(hits[0][1])
        methods = rankings(q, hits)
        ranks.append({name: ids.index(target) + 1 if target in ids else 0
                      for name, ids in methods.items()})
    metrics = {}
    for name in ranks[0]:
        values = [row[name] for row in ranks]
        metrics[name] = (mean(0 < r <= 3 for r in values), mean(1 / r if r else 0 for r in values))
    # Highest hit rate, then highest reciprocal rank.
    best = max(metrics, key=metrics.get)
    oos_scores = [dense(q)[0][1] for q in outside]
    sweep = []
    for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        accepted = sum(s >= t for s in scores)
        refused = sum(s < t for s in oos_scores)
        sweep.append([t, accepted / len(scores), refused / len(oos_scores),
                      (accepted + refused) / (len(scores) + len(oos_scores))])
    threshold = max(sweep, key=lambda row: row[3])[0]
    return golden, ranks, metrics, sweep, best, threshold
