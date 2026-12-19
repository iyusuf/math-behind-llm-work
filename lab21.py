"""Lab 2.1: conditional probability from counts (a bigram model)."""
from collections import Counter, defaultdict
from corpus import load_docs, tokenize

docs = load_docs()
sentences = [tokenize(d, keep_stopwords=True) for d in docs]

unigram = Counter(w for s in sentences for w in s)
bigram = defaultdict(Counter)  # bigram[prev][next] = count
for s in sentences:
    for prev, nxt in zip(s, s[1:]):
        bigram[prev][nxt] += 1


def p(word):
    """P(word): the chance that a word picked at random is this one."""
    return unigram[word] / sum(unigram.values())


def p_next(prev):
    """P(next | prev) for every next word seen after prev, highest first."""
    total = sum(bigram[prev].values())
    return {w: c / total for w, c in bigram[prev].most_common()} if total else {}


if __name__ == "__main__":
    print(f"P(inspection)          = {p('inspection'):.3f}")
    print(f"P(inspection | bridge) = {p_next('bridge').get('inspection', 0):.3f}")
    for prev in ["bridge", "billable", "the"]:
        top = [(w, round(q, 2)) for w, q in list(p_next(prev).items())[:4]]
        print(f"after '{prev}' ({len(p_next(prev))} options):", top)

    # a whole sentence: multiply the conditionals, word by word
    words, prob = "the bridge deck".split(), 1.0
    prob *= p(words[0])
    for prev, nxt in zip(words, words[1:]):
        prob *= p_next(prev).get(nxt, 0)
    print(f"P('the bridge deck') = {prob:.5f}")
