"""Selective risk control: pick the lowest confidence threshold such that, with
probability >= 1-delta over the calibration set, the error rate among accepted
answers is <= alpha. Uses Clopper-Pearson upper bounds
over a fixed grid with a Bonferroni correction."""
import numpy as np
from scipy.stats import beta


def cp_upper(k, n, delta):
    if n == 0 or k >= n:
        return 1.0
    return float(beta.ppf(1 - delta, k + 1, n - k))


def select_threshold(conf, correct, alpha=0.1, delta=0.1, grid=None):
    """Fixed grid of thresholds + Bonferroni (delta / |grid|). Returns the lowest
    certified threshold (max coverage), or None if nothing can be certified."""
    grid = np.linspace(0.01, 0.99, 99) if grid is None else np.asarray(grid)
    conf, correct = np.asarray(conf), np.asarray(correct)
    d = delta / len(grid)
    ok = []
    for t in grid:
        acc = conf >= t
        n, k = int(acc.sum()), int((1 - correct[acc]).sum())
        if n > 0 and cp_upper(k, n, d) <= alpha:
            ok.append(float(t))
    return min(ok) if ok else None


def apply_threshold(conf, t):
    conf = np.asarray(conf)
    return np.zeros(len(conf), bool) if t is None else conf >= t
