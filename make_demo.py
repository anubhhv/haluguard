"""Build a self-contained demo.html from a features.jsonl file."""
import argparse, json
import numpy as np
from haluguard.calibrate import MetaCalibrator, FEATS
from haluguard.metrics import auroc, aurc, ece, risk_coverage
from haluguard.selective import select_threshold, apply_threshold

ap = argparse.ArgumentParser()
ap.add_argument("--features", default="features.jsonl")
ap.add_argument("--out", default="demo.html")
ap.add_argument("--delta", type=float, default=0.1)
ap.add_argument("--synthetic", action="store_true", help="label the demo as synthetic data")
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.features)]
X = np.array([[r[f] for f in FEATS] for r in rows]); y = np.array([r["correct"] for r in rows])
idx = np.random.RandomState(0).permutation(len(y)); n = len(y)
tr, ca, te = idx[: n // 2], idx[n // 2 : 3 * n // 4], idx[3 * n // 4 :]
cal = MetaCalibrator().fit(X[tr], y[tr])
p_ca, p_te = cal.predict_proba(X[ca]), cal.predict_proba(X[te])

cov, risk = risk_coverage(p_te, y[te]); step = max(1, len(cov) // 200)
alphas = []
for al in np.round(np.arange(0.02, 0.41, 0.01), 2):
    t = select_threshold(p_ca, y[ca], float(al), a.delta)
    alphas.append({"alpha": float(al), "thr": t})
base = {"meta (combined)": p_te, "token entropy": -X[te][:, 0],
        "semantic entropy": -X[te][:, 1], "answer agreement": X[te][:, 3]}
data = {
    "synthetic": a.synthetic, "n": n, "n_test": len(te), "base_acc": float(y.mean()), "delta": a.delta,
    "curve": {"cov": cov[::step].round(4).tolist(), "risk": risk[::step].round(4).tolist()},
    "alphas": alphas, "ece": ece(p_te, y[te]),
    "metrics": [{"name": k, "auroc": float(auroc(s, y[te])), "aurc": aurc(s, y[te])} for k, s in base.items()],
    "rows": [{"q": rows[i]["question"], "a": rows[i]["greedy"], "p": float(p), "ok": int(rows[i]["correct"])}
             for i, p in zip(te, p_te)],
}
html = open("demo_template.html").read().replace("/*DATA*/null", json.dumps(data))
open(a.out, "w").write(html); print("wrote", a.out)
