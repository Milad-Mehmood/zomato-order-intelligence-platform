"""Test selection independently of policy names, then compare live replies."""
import json
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app
from app.policy_review import PolicyReview
from app.support import select_source


def main():
    test = PolicyReview([{"doc_id": "a", "text": "yellow melon"},
                         {"doc_id": "b", "text": "cancelled refund"},
                         {"doc_id": "c", "text": "cancelled cabbage"}])
    assert select_source("cancelled refund", ["a", "b"], test) == "b"
    assert select_source("cancelled refund", ["a", "c"], test) == "a"
    assert select_source("refund", ["a", "b"], test) == "a"
    assert select_source("cancelled", ["a", "b", "c"], test) == "a"
    assert select_source("peach", ["a", "b"], test) == "a"
    code = PolicyReview([{"doc_id": "DOC-77", "text": "melon"}, {"doc_id": "DOC-88", "text": "carrot"}])
    assert select_source("DOC-77", ["DOC-88", "DOC-77"], code) == "DOC-77"
    print("Promotion, shortlist restriction, weak evidence, tie and no-match checks passed", flush=True)
    baseline = json.loads(Path("reports/baseline/partD_judgments.json").read_text())
    golden = json.loads(Path("data/golden_set.json").read_text())
    policies = {d["doc_id"]: d["text"] for d in json.loads(Path("data/help_center.json").read_text())}
    with TestClient(app) as client:
        for i, (old, case) in enumerate(zip(baseline, golden, strict=True), 1):
            expected = case["expected_doc_id"]
            if old["sources"] == [expected]:
                continue
            response = client.post("/support/ask", json={"question": case["question"]})
            assert response.status_code == 200
            data = response.json()
            print(i, data["sources"], data["answer"], flush=True)
            assert not data["refused"] and data["sources"] == [expected]
            assert data["answer"] == policies[expected]


if __name__ == "__main__":
    main()
