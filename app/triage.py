"""Deterministic ticket triage. None denotes an invalid response."""
import json
import torch
from app.language import load

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]


def parse(raw):
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    if isinstance(value, dict) and list(value) == ["category"] and value["category"] in LABELS:
        return value["category"]
    return None


@torch.inference_mode()
def constrained(text, prompt, kind="routing"):
    """Greedy grammar decoding for one ticket or a batch of tickets."""
    single = isinstance(text, str)
    tickets = [text] if single else text
    if not tickets:
        return []
    tok, model = load(kind)
    prefix = '{"category":"'
    prompts = []
    for ticket in tickets:
        chat = [{"role": "user", "content": prompt.replace("{text}", ticket)}]
        prompts.append(tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) + prefix)
    batch = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
    # The prefix is forced. Each legal label starts with a different token,
    # so the rest of the JSON is forced after a single greedy decision.
    choices = [tok.encode(label, add_special_tokens=False)[0] for label in LABELS]
    assert len(set(choices)) == len(LABELS)
    output = model.generate(**batch, do_sample=False, max_new_tokens=1,
                            pad_token_id=tok.pad_token_id,
                            prefix_allowed_tokens_fn=lambda *_: choices)
    by_token = dict(zip(choices, LABELS))
    labels = [parse(prefix + by_token.get(token, "") + '"}') for token in output[:, -1].tolist()]
    return labels[0] if single else labels


def classify_ticket(text, prompt):
    return constrained(text, prompt)
