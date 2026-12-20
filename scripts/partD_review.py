"""Offline support routing diagnostic. No inference, model downloads or API writes."""

import json
from pathlib import Path

from app.policy_review import PolicyReview


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    reviewer = PolicyReview(load("data/help_center.json"))
    recorded = load("reports/baseline/partD_judgments.json")
    golden = load("data/golden_set.json")
    outside = load("data/oos_questions.json")
    assert len(recorded) == len(golden) == 16 and len(outside) == 8
    rows = []
    wrong, flagged, recovered, unnecessary = 0, 0, 0, 0
    for i, (record, target) in enumerate(zip(recorded, golden), 1):
        assert record["question"] == target["question"]
        source = next(iter(record["sources"]), None)
        action, candidate, reason = reviewer.assess(record["question"], source)
        expected = target["expected_doc_id"]
        if source != expected:
            wrong += 1
            flagged += action == "review"
            recovered += candidate == expected
        else:
            unnecessary += action == "review"
        rows.append(f"| {i} | {source} | {candidate or '—'} | {expected} | {action} | {reason} |")
    outside_rows = []
    for q in outside:
        _, candidate, _ = reviewer.assess(q)
        outside_rows.append(f"| {q} | {candidate or '—'} |")
    no_candidate = sum(reviewer.assess(q)[1] is None for q in outside)
    report = f"""# Second opinion on the original retrieval results

This offline diagnostic leaves the measured support responses and user ratings unchanged. It tests whether a second retrieval method could help a human spot an incorrect source. It does not evaluate generated answer quality.

For each question and indexed policy, extract content words, document codes and shared concepts such as preparation or cancellation. Sum the inverse document frequencies of the distinct shared features. Withhold the suggestion on a tie or zero score. Ask a human to check disagreements and weak matches, including single signals without a matching document code. This table describes the baseline. The revised assistant separately checks whether the suggestion has enough evidence to promote it within the shortlist.

| Question ID | Recorded source | Lexical suggestion | Expected | Routing | Reason |
| --- | --- | --- | --- | --- | --- |
""" + "\n".join(rows) + f"""

The second opinion flagged {flagged} of {wrong} incorrect sources and suggested the expected policy in {recovered} of those {wrong} cases. It also escalated {unnecessary} of {len(golden)-wrong} correct sources. Total review load was {flagged+unnecessary}/{len(golden)}.

## Outside questions

Individual outside responses were not saved in the baseline judgement file. The following is a standalone check of whether the fallback proposes any candidate, without assuming how the original system answered each question.

| Outside question | Candidate |
| --- | --- |
""" + "\n".join(outside_rows) + f"""

The lexical method withheld a candidate for {no_candidate}/{len(outside)} outside questions. Any remaining suggestions are spurious because overlapping words alone cannot establish that a policy covers a request. Keep the existing refusal for rejected queries and never use a lexical suggestion to override it.

The vocabulary was informed by observed errors. These are exploratory results on the original benchmark. Before deployment, measure missed errors and staff workload on fresh paraphrases and unsupported requests, including requests sharing product names with valid policies."""
    Path("reports/partD_review.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
