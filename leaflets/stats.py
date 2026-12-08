"""Seed aggregation and paired bootstrap significance testing."""
import numpy as np

def mean_std_over_seeds(df, metric):
    """Corpus mean per seed, then mean and sample std across seeds (std=0 for deterministic systems)."""
    per_seed = df.groupby("seed")[metric].mean()
    return per_seed.mean(), (per_seed.std(ddof=1) if len(per_seed) > 1 else 0.0)

def paired_bootstrap(a, b, iters=1000, seed=0):
    """a, b: per-leaflet scores (same leaflets, same order). Returns (delta, p) for H1: mean(a) > mean(b).
    p = share of resamples in which a does not beat b (Koehn 2004 style)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))    # e.g. numeric recall is undefined for leaflets with no numbers
    a, b = a[ok], b[ok]
    if len(a) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(iters, len(a)))
    diffs = a[idx].mean(1) - b[idx].mean(1)
    return float(a.mean() - b.mean()), float((diffs <= 0).mean())
