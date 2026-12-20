"""Public support interface used by the evaluation script and FastAPI."""
from pathlib import Path

from app.language import generate
from app.retrieval import DOCUMENTS, POLICIES, dense, rankings
from guardrails.input_guard import SUPPORT, harmful, injection
from guardrails.output_guard import mask

# Fixed by scripts/partD_evaluate.py. The benchmark checks these values.
METHOD = "reranked"
THRESHOLD = 0.25
REFUSAL = "I don't have information about that. Please contact support."


def answer(question):
    decisions = {"content": harmful(question), "threshold": "not run"}

    def result(text, refused=True, sources=()):
        cleaned = mask(text)
        decisions["redacted"] = cleaned != text
        return dict(answer=cleaned, refused=refused, sources=list(sources), guardrails=decisions)

    if decisions["content"] == "support":
        return result(SUPPORT, refused=False)
    if decisions["content"] == "block":
        return result("I can help with an order if we keep the conversation respectful.")
    if not Path("chroma_store/chroma.sqlite3").is_file():
        decisions["index"] = "unavailable"
        return result(REFUSAL)
    try:
        decisions.update(injection(question))
        if decisions["injection"]:
            return result(REFUSAL)
        hits = dense(question)
        if not hits or hits[0][1] < THRESHOLD:
            decisions["threshold"] = "refuse"
            return result(REFUSAL)
        decisions["threshold"] = "pass"
        top = rankings(question, hits)[METHOD][0]
        template = Path("prompts/rag_answer.txt").read_text()
        prompt = template.format(context=DOCUMENTS[top], question=question)
        candidate = generate([prompt], 64)[0].strip().strip('"')
    except OSError:
        decisions["models"] = "unavailable"
        return result(REFUSAL)

    # An unsupported paraphrase can change a refund condition. Only release exact quotes.
    if candidate.lower().startswith(("i don't know", "i do not know")):
        decisions["grounding"] = "abstain"
        return result(REFUSAL)
    if candidate != POLICIES[top]:
        decisions["grounding"] = "restored original quote"
        candidate = POLICIES[top]
    else:
        decisions["grounding"] = "verified quote"
    return result(candidate, False, [top])
