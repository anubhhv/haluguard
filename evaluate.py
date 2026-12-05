import argparse, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from haluguard.calibrate import MetaCalibrator, FEATS
from haluguard.metrics import auroc, aurc, ece, risk_coverage
from haluguard.selective import select_threshold, apply_threshold

ap = argparse.ArgumentParser()
ap.add_argument("--features", default="features.jsonl")
ap.add_argument("--delta", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.features)]
X = np.array([[r[f] for f in FEATS] for r in rows]); y = np.array([r["correct"] for r in rows])
idx = np.random.RandomState(a.seed).permutation(len(y))
n = len(y); tr, ca, te = idx[: n // 2], idx[n // 2 : 3 * n // 4], idx[3 * n // 4 :]

cal = MetaCalibrator().fit(X[tr], y[tr])
p_ca, p_te = cal.predict_proba(X[ca]), cal.predict_proba(X[te])

print(f"n={n}  base accuracy={y.mean():.3f}  (train/cal/test = {len(tr)}/{len(ca)}/{len(te)})\n")
scores = {"meta (calibrated)": p_te,
          "-mean_nll": -X[te][:, 0], "-semantic_entropy": -X[te][:, 1],
          "greedy_agreement": X[te][:, 3]}
print(f"{'method':22s} AUROC   AURC")
for k, s in scores.items():
    print(f"{k:22s} {auroc(s, y[te]):.3f}   {aurc(s, y[te]):.3f}")
print(f"\nECE (meta, test): {ece(p_te, y[te]):.3f}\n")

print("Certified selective risk control (delta=%.2f):" % a.delta)
print("alpha  threshold  coverage  test_risk")
for alpha in (0.05, 0.10, 0.20, 0.30):
    t = select_threshold(p_ca, y[ca], alpha, a.delta)
    acc = apply_threshold(p_te, t)
    cov = acc.mean(); risk = (1 - y[te][acc]).mean() if acc.any() else float("nan")
    print(f"{alpha:.2f}   {str(None if t is None else round(t,3)):9s}  {cov:.3f}     {risk:.3f}")

plt.figure(figsize=(5, 4))
for k, s in scores.items():
    c, r = risk_coverage(s, y[te]); plt.plot(c, r, label=k)
plt.xlabel("coverage"); plt.ylabel("risk (error rate on answered)"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("risk_coverage.png", dpi=150)
