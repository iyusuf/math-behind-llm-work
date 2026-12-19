"""Lab 2.2: entropy, and how context shrinks it."""
from collections import Counter, defaultdict
import numpy as np
from lab21 import sentences, unigram, bigram


def entropy(probs):
    """Bits of uncertainty in a probability distribution."""
    p = np.array([x for x in probs if x > 0], dtype=float)
    return float(-np.sum(p * np.log2(p))) + 0.0


def dist(counter):
    """Counts to probabilities."""
    total = sum(counter.values())
    return [c / total for c in counter.values()]


def avg_entropy(table):
    """Entropy of the next word, averaged over contexts by how often each occurs."""
    total = sum(sum(c.values()) for c in table.values())
    return sum(sum(c.values()) / total * entropy(dist(c)) for c in table.values())


trigram = defaultdict(Counter)  # trigram[(a, b)][next] = count
for s in sentences:
    for a, b, c in zip(s, s[1:], s[2:]):
        trigram[(a, b)][c] += 1

if __name__ == "__main__":
    print("fair coin:", entropy([0.5, 0.5]))
    print("four equal answers:", entropy([0.25] * 4))
    print("one answer at 97%:", round(entropy([0.97, 0.01, 0.01, 0.01]), 2))
    print(f"vocabulary of {len(unigram)} words, if all equally likely: {np.log2(len(unigram)):.2f} bits")
    print(f"next word, no context:        {entropy(dist(unigram)):.2f} bits")
    print(f"next word, one word before:   {avg_entropy(bigram):.2f} bits")
    print(f"next word, two words before:  {avg_entropy(trigram):.2f} bits")
    for w in ["the", "bridge", "billable"]:
        print(f"after '{w}': {entropy(dist(bigram[w])):.2f} bits")
