"""Lab 3.4: is B really better than A? The paired bootstrap."""
import numpy as np

rng = np.random.default_rng(0)

# 100 questions, answered by both systems. 1 = right.
# 78 both right, 4 only A right, 7 only B right, 11 both wrong.
A = np.array([1] * 78 + [1] * 4 + [0] * 7 + [0] * 11)
B = np.array([1] * 78 + [0] * 4 + [1] * 7 + [0] * 11)


def interval(diffs, level=0.95):
    tail = (1 - level) / 2 * 100
    return float(np.percentile(diffs, tail)), float(np.percentile(diffs, 100 - tail))


def paired_diffs(a, b, reps=10_000):
    """Resample questions; each question keeps its A result and its B result together."""
    idx = rng.integers(0, len(a), size=(reps, len(a)))
    return b[idx].mean(axis=1) - a[idx].mean(axis=1)


def unpaired_diffs(a, b, reps=10_000):
    """Resample A and B separately, as if they had answered different questions."""
    ia = rng.integers(0, len(a), size=(reps, len(a)))
    ib = rng.integers(0, len(b), size=(reps, len(b)))
    return b[ib].mean(axis=1) - a[ia].mean(axis=1)


if __name__ == "__main__":
    print(f"A scores {A.mean():.2f}, B scores {B.mean():.2f}, difference {B.mean() - A.mean():+.2f}")
    d = paired_diffs(A, B)
    lo, hi = interval(d)
    print(f"paired 95% interval for B - A:   {lo:+.3f} to {hi:+.3f}")
    print(f"share of resamples where B beats A: {np.mean(d > 0):.0%}")
    lo, hi = interval(unpaired_diffs(A, B))
    print(f"unpaired 95% interval for B - A: {lo:+.3f} to {hi:+.3f}")

    # the same rates on more questions
    for times in [4, 16]:
        a, b = np.tile(A, times), np.tile(B, times)
        lo, hi = interval(paired_diffs(a, b, reps=4000))
        verdict = "excludes 0" if lo > 0 or hi < 0 else "includes 0"
        print(f"n = {len(a):4d}: {lo:+.3f} to {hi:+.3f}  {verdict}")
