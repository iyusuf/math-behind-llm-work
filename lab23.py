"""Lab 2.3: what a detail is worth, in bits."""
import numpy as np
from corpus import load_docs, tokenize

docs = load_docs()
words_in = [set(tokenize(d, keep_stopwords=True)) for d in docs]


def surprisal(p):
    """Bits of information in an event that had probability p."""
    return float(-np.log2(p)) + 0.0


def narrow(details):
    """Every document starts equally likely. Keep those that contain every detail."""
    return [i for i, w in enumerate(words_in) if all(d in w for d in details)]


def bits(n):
    """Uncertainty left when n equally likely documents remain."""
    return float(np.log2(n)) if n else float("nan")


if __name__ == "__main__":
    print("surprisal of p=1, 1/2, 1/16:", surprisal(1), surprisal(0.5), surprisal(1 / 16))

    details = ["the", "bridge", "corrosion", "girders"]
    print("\neach detail alone")
    for d in details:
        left = narrow([d])
        print(f"  {d:10} leaves {len(left):2d} of {len(docs)}  removes {bits(len(docs)) - bits(len(left)):.2f} bits")

    print("\ndetails added one at a time")
    prompt, before = [], bits(len(docs))
    print(f"  {'(nothing)':11} leaves {len(docs):2d}  {before:.2f} bits left")
    for d in details:
        prompt.append(d)
        left = narrow(prompt)
        after = bits(len(left))
        print(f"  + {d:9} leaves {len(left):2d}  {after:.2f} bits left  removed {before - after:.2f}")
        before = after
