import numpy as np
from haluguard.selective import select_threshold, apply_threshold
from haluguard.metrics import aurc, ece
from haluguard.uncertainty import semantic_entropy
from haluguard.labels import is_correct

def test_semantic_entropy():
    assert semantic_entropy([0, 0, 0]) == 0
    assert abs(semantic_entropy([0, 1]) - np.log(2)) < 1e-9

def test_labels():
    assert is_correct("The Eiffel Tower", ["eiffel tower"]) == 1
    assert is_correct("Big Ben", ["eiffel tower"]) == 0

def test_risk_control_holds():
    # Over many trials the certified risk should exceed alpha in <= ~delta of runs.
    rng = np.random.RandomState(1); alpha, delta, viol, trials = 0.1, 0.1, 0, 200
    for _ in range(trials):
        def draw(n):
            conf = rng.rand(n); return conf, (rng.rand(n) < conf).astype(int)  # perfectly calibrated
        cc, cy = draw(1000); tc, ty = draw(5000)
        acc = apply_threshold(tc, select_threshold(cc, cy, alpha, delta))
        if acc.any() and (1 - ty[acc]).mean() > alpha: viol += 1
    assert viol / trials <= delta + 0.05

def test_metrics_sane():
    y = np.array([1, 1, 0, 0]); good = np.array([.9, .8, .2, .1])
    assert aurc(good, y) < aurc(good[::-1], y) and ece(good, y) < 0.25
