"""Verify the human comparison independently of the answer generator."""
import json
from pathlib import Path
from statistics import mean
from scripts.partD_evaluate import aligned_scores, human_comparison, report


def main():
    records = json.loads(Path("reports/partD_judgments.json").read_text())
    review = json.loads(Path("reports/partD_human_scores.json").read_text())
    golden = json.loads(Path("data/golden_set.json").read_text())
    saved = Path("reports/partD_support_assistant.md").read_text()
    assert len(records) == len(golden) == 16
    assert len(review["pairs"]) == len(review["scores"]) == 8
    for i, pair in enumerate(review["pairs"]):
        assert pair["question"] == records[i]["question"] == golden[i]["question"]
        assert pair["answer"] == records[i]["answer"]
    for label, key in [("Final judge", "score"), ("Raw Qwen", "model_score")]:
        gaps = [abs(score - records[i]["judge"]["accuracy"][key])
                for i, score in enumerate(review["scores"]) if score is not None]
        if not gaps:
            assert "No human ratings" in saved
            continue
        within = sum(d <= 1 for d in gaps) / len(gaps)
        row = f"| {label} | {mean(gaps):.3f} | {within:.1%} | {gaps.count(0)}/{len(gaps)} |"
        assert row in saved
        print(row)
    report.clear()
    summary = human_comparison(records)
    assert saved.endswith("\n\n".join(report + [summary]) + "\n")
    for field in ("question", "answer"):
        changed = [dict(row) for row in records]
        changed[0][field] += " changed"
        sample = dict(review, scores=[4] * 8)
        assert aligned_scores(changed, sample) == [None] + [4] * 7
        try:
            human_comparison(changed)
        except ValueError as exc:
            assert "fresh human scores" in str(exc)
        else:
            raise AssertionError("Stale ratings were accepted")
    print("Pending human ratings", [i for i, h in enumerate(review["scores"], 1) if h is None])
    print("All eight pairs verified. Changed questions and answers rejected.")


if __name__ == "__main__":
    main()
