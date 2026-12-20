"""Rebuild the local cosine index from the small help centre corpus."""
from app.language import encode
from app.retrieval import DOCUMENTS, POLICIES, NAME, client, collection, dense
import numpy as np


def split(text, size=300):
    if len(text) <= size:
        return [text]
    end = text.rfind(" ", 0, size + 1)
    if end <= 0:
        end = size
    return [text[:end]] + split(text[end:].lstrip(), size)


def build():
    for texts in (POLICIES, DOCUMENTS):
        assert len(texts) == 18 and all(split(t) == [t] for t in texts.values())
    embeddings = encode(list(DOCUMENTS.values()))
    assert embeddings.shape == (18, 384)
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-6, rtol=0)
    store = client()
    if NAME in [item.name for item in store.list_collections()]:
        collection.cache_clear()
        store.delete_collection(NAME)
    index = store.create_collection(NAME, metadata={"hnsw:space": "cosine"}, embedding_function=None)
    index.add(ids=list(DOCUMENTS), documents=list(DOCUMENTS.values()), embeddings=embeddings.tolist(),
              metadatas=[{"category": key.split("-")[1]} for key in DOCUMENTS])
    assert index.count() == 18
    print("Cosine index", index.count(), "documents, 384 dimensions, norms verified.",
          "Max lengths", max(map(len, POLICIES.values())), max(map(len, DOCUMENTS.values())),
          "RF query", dense("When is my order refunded?", "RF"))


if __name__ == "__main__":
    build()
