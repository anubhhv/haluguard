from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATS = ["mean_nll", "semantic_entropy", "n_clusters", "greedy_agreement"]


class MetaCalibrator:
    """Combines uncertainty features into a calibrated P(correct)."""

    def __init__(self, C=1.0):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]
