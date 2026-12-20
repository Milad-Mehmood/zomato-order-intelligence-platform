"""Constrained Qwen rating with auditable, deterministic evidence per dimension."""
from pathlib import Path

import torch
from app.language import load
from app.retrieval import POLICIES, tokens
from guardrails.output_guard import mask

DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")


@torch.inference_mode()
def judge(item, response):
    question = item["question"]
    answer = response["answer"]
    expected = POLICIES[item["expected_doc_id"]]
    source = " ".join(POLICIES[s] for s in response["sources"])
    rubric = Path("prompts/judge_rubric.txt").read_text()
    case = f"Question: {question}\nExpected policy: {expected}\nSource: {source}\nAnswer: {answer}"
    prompts = [[{"role": "user", "content": f"{rubric}\n{case}\nRate only {name}. Reply with one digit from 1 to 5."}]
               for name in DIMENSIONS]
    tok, model = load("chat")
    batch = tok.apply_chat_template(prompts, add_generation_prompt=True, return_tensors="pt",
                                    padding=True, return_dict=True)
    # Restrict the first generated token to the five legal single-token scores.
    digits = [tok.encode(str(i), add_special_tokens=False) for i in range(1, 6)]
    assert all(len(d) == 1 for d in digits)
    logits = model(**batch, logits_to_keep=1).logits[:, -1, [d[0] for d in digits]]
    scores = logits.argmax(dim=1).add(1).tolist()
    common = set(tokens(question)) & set(tokens(answer))
    evidence = [
        "Exact expected policy" if answer == expected else "Does not quote the expected policy",
        "Exact source quote" if source == answer else "No matching quote",
        f"{len(common)} distinct terms shared with the question",
        f"{len(tokens(answer))} words, {answer.count('!')} exclamations",
        "No residual sensitive patterns" if mask(answer) == answer else "Sensitive text detected",
    ]
    return {name: {"score": score, "reason": reason}
            for name, score, reason in zip(DIMENSIONS, scores, evidence)}
