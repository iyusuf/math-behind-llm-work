"""Lab 2.4: temperature, sampling, and measuring spread."""
import numpy as np
from corpus import tokenize
from lab13 import cosine
from lab21 import bigram
from lab22 import entropy

rng = np.random.default_rng(0)


def softmax(scores, T=1.0):
    """Scores to probabilities. T below 1 sharpens, T above 1 flattens."""
    z = np.array(scores, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()


def spread(answers):
    """0 = all answers use the same words. 1 = no two answers share a word."""
    vocab = sorted({w for a in answers for w in tokenize(a)})
    V = np.array([[tokenize(a).count(w) for w in vocab] for a in answers], dtype=float)
    pairs = [(i, j) for i in range(len(V)) for j in range(i + 1, len(V))]
    return 1 - float(np.mean([cosine(V[i], V[j]) for i, j in pairs]))


if __name__ == "__main__":
    print("scores (2, 1, 0)")
    for T in [0.5, 1.0, 2.0]:
        p = softmax([2, 1, 0], T)
        print(f"  T={T}: {np.round(p, 3)}  entropy {entropy(p):.2f} bits")

    # the next word after 'the' in the bigram model; score = log of the count
    words = list(bigram["the"])
    scores = np.log([bigram["the"][w] for w in words])
    print(f"\nnext word after 'the' ({len(words)} options)")
    for T in [0.25, 1.0, 4.0]:
        p = softmax(scores, T)
        draws = rng.choice(words, size=20, p=p)
        print(f"  T={T}: top word '{words[int(np.argmax(p))]}' at {p.max():.2f}, "
              f"entropy {entropy(p):.2f} bits, {len(set(draws))} distinct words in 20 draws")

    # stand-ins for model answers; replace with real outputs from your own prompt
    vague = [
        "Inspect the bridge and write a report on any damage.",
        "Look at the bridge deck, note defects, and plan repairs.",
        "Review past inspection records before visiting the bridge.",
    ]
    specific = [
        "Check the steel bearings for corrosion and rate the deck.",
        "Rate the deck and check the steel bearings for corrosion.",
        "Check steel bearings for corrosion, then rate the deck condition.",
    ]
    print(f"\nspread of answers to a vague prompt:    {spread(vague):.2f}")
    print(f"spread of answers to a specific prompt: {spread(specific):.2f}")
