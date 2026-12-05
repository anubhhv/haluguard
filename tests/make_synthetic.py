import json, numpy as np
rng = np.random.RandomState(0); N = 1500
with open("synthetic.jsonl", "w") as f:
    for i in range(N):
        c = int(rng.rand() < 0.5)
        f.write(json.dumps({"question": f"Synthetic question #{i}", "greedy": "answer", "correct": c,
                            "mean_nll": float(abs(rng.normal(0.3 if c else 0.8, 0.4))),
                            "semantic_entropy": float(abs(rng.normal(0.4 if c else 1.0, 0.5))),
                            "n_clusters": int(1 + rng.poisson(0.5 if c else 1.8)),
                            "greedy_agreement": float(np.clip(rng.normal(0.8 if c else 0.4, 0.25), 0, 1))}) + "\n")
