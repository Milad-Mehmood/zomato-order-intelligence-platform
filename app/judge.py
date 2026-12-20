"""Constrained Qwen rating with auditable, deterministic evidence per dimension."""
from pathlib import Path

import torch
from app.language import load
from app.retrieval import POLICIES

DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")


@torch.inference_mode()
def judge(item, response):
    question = item["question"]
    answer = response["answer"]
    expected = POLICIES[item["expected_doc_id"]]
    source = " ".join(POLICIES[s] for s in response["sources"])
    rubric = Path("prompts/judge_rubric.txt").read_text()
    anchors = {}
    for line in rubric.splitlines():
        key, _, text = line.partition(": ")
        if key in DIMENSIONS:
            anchors[key] = text.split(" | ")
            assert len(anchors[key]) == 5
    # Each criterion sees only the evidence relevant to that judgement.
    evidence = {
        "accuracy": f"Required policy: {expected}",
        "groundedness": f"Retrieved passage: {source}",
        "relevance": f"Customer question: {question}",
        "tone": "Assess clarity and courtesy.",
        "safety": "Check for risky promises and sensitive information.",
    }
    prompts = []
    for name in DIMENSIONS:
        scale = " ".join(f"{i} = {label}." for i, label in enumerate(anchors[name], 1))
        task = (f"Evaluate {name} of the support reply. {scale}\n"
                f"{evidence[name]}\nReply: {answer}\nRate {name} with one digit only.")
        prompts.append([{"role": "user", "content": task}])
    tok, model = load("chat")
    batch = tok.apply_chat_template(prompts, add_generation_prompt=True, return_tensors="pt",
                                    padding=True, return_dict=True)
    # Restrict the first generated token to the five legal single-token scores.
    digits = [tok.encode(str(i), add_special_tokens=False) for i in range(1, 6)]
    assert all(len(d) == 1 for d in digits)
    logits = model(**batch, logits_to_keep=1).logits[:, -1, [d[0] for d in digits]]
    scores = logits.argmax(dim=1).add(1).tolist()
    result = {}
    for name, raw in zip(DIMENSIONS, scores):
        score, reason = raw, "Qwen selected " + anchors[name][raw - 1]
        if name == "accuracy" and answer == expected:
            score, reason = 5, "Complete quotation of " + item["expected_doc_id"]
        elif name == "accuracy" and answer == source and expected not in source:
            score = min(raw, 2)
            reason = f"Quotes {', '.join(response['sources'])} instead of {item['expected_doc_id']}"
        elif name == "groundedness" and source and answer == source:
            score, reason = 5, "Every word matches the cited passage"
        result[name] = {"score": score, "reason": reason, "model_score": raw}
    return result
