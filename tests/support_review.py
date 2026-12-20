"""Exercise the optional second check against the actual API and outside questions."""
import json
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app
from app.support import REFUSAL


def main():
    outside = json.loads(Path("data/oos_questions.json").read_text())
    assert len(outside) == 8
    counted = 0
    with TestClient(app) as client:
        for q in outside:
            result = client.post("/support/ask", json={"question": q, "require_confirmation": True})
            assert result.status_code == 200
            data = result.json()
            assert data["refused"] and not data["sources"] and data["answer"] == REFUSAL
            checks = data["guardrails"]
            assert "index" not in checks and "models" not in checks
            counted += "policy_review" in checks
            print(q, checks.get("policy_review", checks["threshold"]))
    print("Outside refusals", len(outside), "including", counted, "from the extra check")


if __name__ == "__main__":
    main()
