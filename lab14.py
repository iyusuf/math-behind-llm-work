"""Lab 1.4: compress the document-word matrix with SVD."""
import numpy as np
from lab11 import embed, X, vocab
from lab13 import cosine

U, S, Vt = np.linalg.svd(X, full_matrices=False)
k = 4
docs_k = U[:, :k] * S[:k]  # each document as k numbers


def embed_k(text):
    """Project a query onto the top k directions."""
    return embed(text) @ Vt[:k].T


if __name__ == "__main__":
    print("matrix shape:", X.shape, "-> compressed shape:", docs_k.shape)
    print("singular values:", np.round(S[:8], 2))
    kept = np.sum(S[:k] ** 2) / np.sum(S**2)
    print(f"top {k} directions keep {kept:.0%} of the squared weight")

    for d in range(k):
        top = np.argsort(-np.abs(Vt[d]), kind="stable")[:5]
        print(f"direction {d}:", [vocab[j] for j in top])

    query = "girders"
    q, qk = embed(query), embed_k(query)
    print(f"query '{query}': doc | word space | compressed space")
    for i in range(min(8, len(X))):
        print(f"{i:3d} | {cosine(X[i], q):.3f} | {cosine(docs_k[i], qk):.3f}")
