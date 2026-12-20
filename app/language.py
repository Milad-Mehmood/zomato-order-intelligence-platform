"""CPU inference for the four public checkpoints. No remote code execution."""
from functools import lru_cache
from app.checkpoints import checkpoint

import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification

torch.set_num_threads(2)
torch.manual_seed(42)
CHECKPOINTS = {
    "dense": ("sentence-transformers/all-MiniLM-L6-v2", AutoModel),
    "cross": ("cross-encoder/ms-marco-MiniLM-L-6-v2", AutoModelForSequenceClassification),
    "routing": ("Qwen/Qwen2.5-1.5B-Instruct", AutoModelForCausalLM),
    "chat": ("Qwen/Qwen2.5-0.5B-Instruct", AutoModelForCausalLM),
}


@lru_cache(maxsize=4)
def load(kind):
    path, loader = CHECKPOINTS[kind]
    path = checkpoint(path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    if kind in ("chat", "routing"):
        tokenizer.padding_side = "left"
    model = loader.from_pretrained(path, use_safetensors=True, dtype=torch.bfloat16 if kind in ("chat", "routing") else torch.float32)
    return tokenizer, model.eval()


@torch.inference_mode()
def encode(texts):
    tok, model = load("dense")
    inputs = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    mask = inputs.attention_mask.unsqueeze(-1)
    hidden = model(**inputs).last_hidden_state
    pooled = (hidden * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(pooled, dim=1).numpy()


@torch.inference_mode()
def rerank(question, texts):
    tok, model = load("cross")
    pairs = tok([question] * len(texts), texts, padding=True, truncation=True,
                max_length=512, return_tensors="pt")
    return model(**pairs).logits.flatten().tolist()


@torch.inference_mode()
def generate(prompts, limit):
    tok, model = load("chat")
    inputs = tok.apply_chat_template(
        [[{"role": "user", "content": prompt}] for prompt in prompts],
        add_generation_prompt=True, return_tensors="pt", padding=True, return_dict=True,
    )
    output = model.generate(**inputs, do_sample=False, max_new_tokens=limit,
                            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return tok.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
