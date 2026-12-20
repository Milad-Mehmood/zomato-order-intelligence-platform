"""Search the synthetic policy corpus with dense and lexical evidence."""
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings
from app.language import encode, rerank

POLICIES = {d["doc_id"]: d["text"] for d in json.loads(Path("data/help_center.json").read_text())}
DOCUMENTS = {key: f"{key}: {text}" for key, text in POLICIES.items()}
NAME = "support_policies"


@lru_cache(maxsize=1)
def client():
    return chromadb.PersistentClient(path="chroma_store", settings=Settings(anonymized_telemetry=False))


@lru_cache(maxsize=1)
def collection():
    return client().get_collection(NAME, embedding_function=None)


def dense(question, category=None):
    result = collection().query(
        query_embeddings=encode([question]).tolist(), n_results=10 if category is None else 3,
        where={"category": category} if category else None,
    )
    return [(key, 1 - dist) for key, dist in zip(result["ids"][0], result["distances"][0])]


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


COUNTS = {key: Counter(tokens(text)) for key, text in DOCUMENTS.items()}
DF = Counter(word for counts in COUNTS.values() for word in counts)
AVG_LENGTH = sum(c.total() for c in COUNTS.values()) / len(COUNTS)


def bm25(question, k1=1.5, b=0.75):
    scores = {}
    for key, counts in COUNTS.items():
        penalty = k1 * (1 - b + b * counts.total() / AVG_LENGTH)
        score = 0
        for word in tokens(question):
            idf = math.log1p((len(COUNTS) - DF[word] + 0.5) / (DF[word] + 0.5))
            score += idf * counts[word] * (k1 + 1) / (counts[word] + penalty)
        if score > 0:
            scores[key] = score
    return sorted(scores, key=scores.get, reverse=True)[:10]


def fuse(left, right):
    scores = Counter()
    for ranking in (left, right):
        for rank, key in enumerate(ranking[:10], start=1):
            scores[key] += 1 / (60 + rank)
    return [key for key, _ in scores.most_common(10)]


def rankings(question, matches):
    semantic = [key for key, score in matches]
    lexical = bm25(question)
    hybrid = fuse(semantic, lexical)
    scores = rerank(question, [DOCUMENTS[key] for key in hybrid])
    cross = [key for _, key in sorted(zip(scores, hybrid), reverse=True)]
    return {"dense": semantic, "BM25": lexical, "hybrid": hybrid, "reranked": cross}
