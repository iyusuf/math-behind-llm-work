"""Lab 1.3: cosine similarity and top-k retrieval."""
import numpy as np
from lab11 import docs, embed, X


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def search(query, k=3):
    """Return the k best (score, document number) pairs."""
    q = embed(query)
    scores = np.array([cosine(x, q) for x in X])
    order = np.argsort(-scores, kind="stable")[:k]
    return [(round(float(scores[i]), 3), int(i)) for i in order]


if __name__ == "__main__":
    query = "bridge inspection corrosion"
    hits = search(query, k=4)
    for score, i in hits:
        print(f"{score:.3f}  doc {i}: {docs[i][:60]}")

    q, weak = embed(query), hits[3][1]
    print(f"doc {weak} once: {cosine(embed(docs[weak]), q):.3f}")
    print(f"doc {weak} pasted three times: {cosine(embed(docs[weak] * 3), q):.3f}")
    print("a query that shares no words:", search("girder rust", k=1))
