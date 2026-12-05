import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(conf, correct):
    """How well `conf` (higher = more likely correct) separates correct from wrong."""
    return roc_auc_score(correct, conf)


def risk_coverage(conf, correct):
    order = np.argsort(-np.asarray(conf), kind="stable")
    c = np.asarray(correct)[order]
    n = np.arange(1, len(c) + 1)
    risk = np.cumsum(1 - c) / n
    return n / len(c), risk


def aurc(conf, correct):
    """Area under risk-coverage curve. Lower is better."""
    _, risk = risk_coverage(conf, correct)
    return float(risk.mean())


def ece(conf, correct, bins=10):
    conf, correct = np.asarray(conf), np.asarray(correct)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)
