"""Deterministic ticket triage. None denotes an invalid response."""
import json
from app.language import generate

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]


def parse(raw):
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    if isinstance(value, dict) and list(value) == ["category"] and value["category"] in LABELS:
        return value["category"]
    return None


def classify_ticket(text, prompt):
    """Accept one text or a batch. Batching amortises CPU decoding cost."""
    single = isinstance(text, str)
    tickets = [text] if single else text
    responses = generate([prompt.replace("{text}", t) for t in tickets], 24)
    labels = [parse(raw) for raw in responses]
    return labels[0] if single else labels
