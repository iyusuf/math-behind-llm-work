"""Lab 3.2: the bootstrap, resampling the results you have."""
import numpy as np

rng = np.random.default_rng(0)
results = np.array([1] * 41 + [0] * 9)  # one eval result: 41 of 50 correct


def bootstrap(x, stat=np.mean, B=10_000):
    """Resample x with replacement B times; return the statistic of each resample."""
    idx = rng.integers(0, len(x), size=(B, len(x)))
    return np.array([stat(row) for row in x[idx]])


if __name__ == "__main__":
    means = bootstrap(results)
    p, n = results.mean(), len(results)
    print(f"observed score: {p:.2f}")
    print("first five resampled scores:", np.round(means[:5], 2))
    print(f"bootstrap standard error: {means.std():.4f}")
    print(f"formula standard error:   {np.sqrt(p * (1 - p) / n):.4f}")

    # a statistic with no handy formula: the 90th percentile of response time
    seconds = rng.lognormal(mean=0.5, sigma=0.5, size=50)
    p90 = lambda v: np.percentile(v, 90)
    boot = bootstrap(seconds, stat=p90, B=5000)
    print(f"90th percentile response time: {p90(seconds):.2f} s, bootstrap standard error {boot.std():.2f} s")
