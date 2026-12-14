"""Shared loader and classifier (same as analyze.py)."""
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import os
EP = Path(__file__).resolve().parent.parent / ("epochs_causal" if os.environ.get("ERRP_CAUSAL") == "1" else "epochs")


def model():
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def flat(X, t_max=None):
    if t_max is not None:
        X = X[:, :, :t_max]
    return X.reshape(len(X), -1)


def fit_score(Xtr, ytr, Xte):
    m = model().fit(Xtr, ytr)
    return m, m.decision_function(Xte), m.decision_function(Xtr)


def _load(s, k):
    d = np.load(EP / f"s{s}_sess{k}.npz")
    return d["X"], d["y"], d["run"]


DATA = {(s, k): _load(s, k) for s in range(1, 7) for k in (1, 2)}
