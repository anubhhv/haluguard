import numpy as np


class NLI:
    def __init__(self, name="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        self.ent = [i for i, l in self.model.config.id2label.items() if l.lower().startswith("entail")][0]

    def entails(self, premise, hypothesis):
        enc = self.tok(premise, hypothesis, return_tensors="pt", truncation=True).to(self.device)
        with self.torch.no_grad():
            logits = self.model(**enc).logits
        return int(logits.argmax(-1)) == self.ent


def cluster_answers(question, answers, nli):
    """Greedy bidirectional-entailment clustering. Returns a cluster id per answer."""
    ids, reps = [], []
    for a in answers:
        for cid, r in enumerate(reps):
            if nli.entails(f"{question} {r}", f"{question} {a}") and nli.entails(f"{question} {a}", f"{question} {r}"):
                ids.append(cid)
                break
        else:
            reps.append(a)
            ids.append(len(reps) - 1)
    return ids


def semantic_entropy(cluster_ids):
    """Discrete semantic entropy: entropy of the empirical distribution over meaning clusters."""
    _, counts = np.unique(cluster_ids, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def build_features(mean_nll, cluster_ids):
    """cluster_ids[0] is the greedy answer; the rest are stochastic samples."""
    greedy, samples = cluster_ids[0], cluster_ids[1:]
    return {
        "mean_nll": float(mean_nll),
        "semantic_entropy": semantic_entropy(cluster_ids),
        "n_clusters": int(len(set(cluster_ids))),
        "greedy_agreement": float(np.mean([s == greedy for s in samples])) if samples else 1.0,
    }
