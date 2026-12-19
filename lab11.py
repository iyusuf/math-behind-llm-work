"""Lab 1.1: turn documents into vectors."""
import numpy as np
from corpus import load_docs, tokenize

docs = load_docs()
vocab = sorted({w for d in docs for w in tokenize(d)})
slot = {w: i for i, w in enumerate(vocab)}


def embed(text):
    """One slot per vocabulary word; the value is how often the word occurs."""
    v = np.zeros(len(vocab))
    for w in tokenize(text):
        if w in slot:
            v[slot[w]] += 1
    return v


def nonzero(v):
    return {vocab[i]: int(v[i]) for i in np.nonzero(v)[0]}


X = np.array([embed(d) for d in docs])  # one row per document

if __name__ == "__main__":
    print("shape (documents, words):", X.shape)
    print("doc 0:", docs[0][:80])
    print("doc 0 as a vector, nonzero slots only:", nonzero(X[0]))
    print("a query as a vector:", nonzero(embed("corrosion on steel girders")))
    print("a query with unknown words:", nonzero(embed("rust on the girder")))
