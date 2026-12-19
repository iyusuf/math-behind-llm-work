"""Lab 3.3: confidence intervals from the bootstrap."""
import numpy as np
from lab32 import results

rng = np.random.default_rng(1)


def ci(x, level=0.95, B=10_000):
    """Percentile bootstrap interval for the mean of x."""
    idx = rng.integers(0, len(x), size=(B, len(x)))
    means = x[idx].mean(axis=1)
    tail = (1 - level) / 2 * 100
    return float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))


if __name__ == "__main__":
    lo, hi = ci(results)
    print(f"41 of 50 correct: score 0.82, 95% interval {lo:.2f} to {hi:.2f}")
    lo, hi = ci(results, level=0.80)
    print(f"same data, 80% interval {lo:.2f} to {hi:.2f}")

    # more questions, narrower interval
    for n in [50, 200, 800]:
        x = (np.arange(n) < round(0.82 * n)).astype(int)
        lo, hi = ci(x)
        print(f"n = {n:3d}: {lo:.3f} to {hi:.3f}  width {hi - lo:.3f}")

    # coverage: how often does the interval contain the truth?
    hits, trials = 0, 1000
    for _ in range(trials):
        x = (rng.random(50) < 0.80).astype(int)
        lo, hi = ci(x, B=2000)
        hits += lo <= 0.80 <= hi
    print(f"the 95% interval contained the true 0.80 in {hits / trials:.1%} of {trials} evals")
