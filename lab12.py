"""Lab 1.2: score documents against a query with the dot product."""
import numpy as np
from lab11 import docs, embed, X


def dot(a, b):
    return float(np.sum(a * b))


if __name__ == "__main__":
    q = embed("bridge inspection corrosion")
    scores = X @ q  # one dot product per document
    order = np.argsort(-scores, kind="stable")[:4]
    for i in order:
        print(f"{scores[i]:3.0f}  doc {i}: {docs[i][:60]}")

    # The weakness is length: paste the fourth-best match three times and it wins.
    weak = order[3]
    print(f"doc {weak} once: {dot(embed(docs[weak]), q):.0f}")
    print(f"doc {weak} pasted three times: {dot(embed(docs[weak] * 3), q):.0f}")
