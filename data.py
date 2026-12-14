"""Synthetic market-like return windows with known regime labels.

Three regimes, all with unit unconditional variance and fat tails (Student-t innovations),
so they differ only in TEMPORAL STRUCTURE (windows are z-scored, so scale carries no signal):
  0 "iid"       : no volatility clustering
  1 "clustered" : symmetric volatility clustering (GARCH)
  2 "leverage"  : clustering + asymmetric response, negative returns raise vol (GJR-GARCH)
Parameters are jittered per window so the classification is not trivial.
"""
import numpy as np

REGIMES = {  # alpha, gamma (asymmetry), beta
    0: (0.00, 0.00, 0.00),
    1: (0.09, 0.00, 0.85),
    2: (0.03, 0.14, 0.85),
}

def _t_innov(rng, shape, df=6):
    z = rng.standard_t(df, size=shape)
    return z / np.sqrt(df / (df - 2))

def simulate(n, length, regime, rng, burn=64):
    a0, g0, b0 = REGIMES[regime]
    jit = lambda x: x * rng.uniform(0.75, 1.25, size=n)
    a, g, b = jit(a0), jit(g0), jit(b0)
    persist = a + g / 2 + b
    s = np.minimum(1.0, 0.97 / np.maximum(persist, 1e-8))   # keep stationary
    a, g, b = a * s, g * s, b * s
    persist = a + g / 2 + b
    omega = 1.0 - persist
    z = _t_innov(rng, (n, length + burn))
    h = np.ones(n)
    r = np.zeros((n, length + burn))
    for t in range(length + burn):
        r[:, t] = np.sqrt(h) * z[:, t]
        h = omega + (a + g * (r[:, t] < 0)) * r[:, t] ** 2 + b * h
    return r[:, burn:]

def zscore(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)

def make_dataset(n_per_class, length=128, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for k in REGIMES:
        xs.append(simulate(n_per_class, length, k, rng)); ys.append(np.full(n_per_class, k))
    x = zscore(np.concatenate(xs)).astype(np.float32)
    y = np.concatenate(ys)
    p = rng.permutation(len(y))
    return x[p], y[p]

def load_prices_csv(path, length=128, stride=32):
    """Optional: build unlabelled windows from real prices (CSV with a 'close' column)."""
    import pandas as pd
    px = pd.read_csv(path)["close"].to_numpy(dtype=float)
    r = np.diff(np.log(px))
    w = np.stack([r[i:i + length] for i in range(0, len(r) - length, stride)])
    return zscore(w).astype(np.float32)
