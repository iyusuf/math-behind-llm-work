"""Lab 3.1: one system, scored many times, gives many scores."""
import numpy as np

rng = np.random.default_rng(0)
TRUE_ACCURACY, N = 0.80, 50


def run_eval(n=N, p=TRUE_ACCURACY):
    """One eval: n questions, each answered right with probability p. 1 = right."""
    return (rng.random(n) < p).astype(int)


def standard_error(p, n):
    """How far a score on n questions typically lands from the true accuracy p."""
    return float(np.sqrt(p * (1 - p) / n))


if __name__ == "__main__":
    scores = np.array([run_eval().mean() for _ in range(1000)])
    print(f"true accuracy {TRUE_ACCURACY:.0%}, {N} questions per eval, 1,000 evals")
    print(f"lowest score {scores.min():.0%}, highest {scores.max():.0%}")
    print(f"middle 95% of scores: {np.percentile(scores, 2.5):.0%} to {np.percentile(scores, 97.5):.0%}")
    print(f"spread of the scores (std): {scores.std():.4f}")
    print(f"formula sqrt(p(1-p)/n):     {standard_error(TRUE_ACCURACY, N):.4f}")
    for n in [50, 200, 800]:
        print(f"n = {n:3d}: standard error {standard_error(0.8, n):.3f}")
