"""Experiments for: can an observer's error-related potential serve as an oversight gate?

Classifier everywhere: shrinkage LDA on flattened (64 ch x 26 samples, 0-800 ms) epochs,
standardized per training set. Metric: ROC AUC (error vs correct). Gate metrics at a
threshold chosen on TRAINING data only to reach 90% error recall.

E1 within-session    leave-one-run-out CV (10 runs/session)
E2 cross-session     train one session, test the other (sessions 50-643 days apart)
E3 recalibration     cross-session model + the first k runs of the new session
E4 cross-subject     train on the other 5 subjects (both sessions), test held-out subject
E5 latency           within-session AUC using only the first t ms after the error
E6 chance            label-permutation AUC under E1 (5 shuffles per session)
"""
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import os
EP = Path(__file__).resolve().parent.parent / ("epochs_causal" if os.environ.get("ERRP_CAUSAL") == "1" else "epochs")
OUT = Path(__file__).resolve().parent.parent / ("results_causal.json" if os.environ.get("ERRP_CAUSAL") == "1" else "results.json")
DAYS = {1: 51, 2: 50, 3: 54, 4: 211, 5: 628, 6: 643}   # dataset description, Table I
FS_DEC = 32
rng = np.random.default_rng(0)


def load(s, k):
    d = np.load(EP / f"s{s}_sess{k}.npz")
    return d["X"], d["y"], d["run"]


def model():
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def flat(X, t_max=None):
    if t_max is not None:
        X = X[:, :, :t_max]
    return X.reshape(len(X), -1)


def gate(train_scores, y_train, test_scores, y_test, recall_target=0.90):
    """Threshold set on training scores; report recall, review load, precision on test."""
    thr = np.quantile(train_scores[y_train == 1], 1 - recall_target)
    flag = test_scores >= thr
    tp = (flag & (y_test == 1)).sum()
    return {"recall": tp / max(1, (y_test == 1).sum()),
            "review_load": flag.mean(),
            "precision": tp / max(1, flag.sum()),
            "false_flag_rate": (flag & (y_test == 0)).sum() / max(1, (y_test == 0).sum())}


def fit_score(Xtr, ytr, Xte):
    m = model().fit(Xtr, ytr)
    return m, m.decision_function(Xte), m.decision_function(Xtr)


def within(X, y, run, t_max=None, shuffle=False):
    yy = rng.permutation(y) if shuffle else y
    scores = np.zeros(len(y))
    for r in np.unique(run):
        te = run == r
        _, s_te, _ = fit_score(flat(X[~te], t_max), yy[~te], flat(X[te], t_max))
        scores[te] = s_te
    return roc_auc_score(yy, scores), scores


R = {"E1": {}, "E2": {}, "E3": {}, "E4": {}, "E5": {}, "E6": {}, "n_trials": {}}
data = {(s, k): load(s, k) for s in range(1, 7) for k in (1, 2)}
for (s, k), (X, y, run) in data.items():
    R["n_trials"][f"S{s}_{k}"] = [int(len(y)), int(y.sum())]

# E1 + E6 + E5
LAT = [4, 6, 8, 10, 13, 16, 19, 22, 26]   # samples at 32 Hz -> 125..800 ms
for (s, k), (X, y, run) in data.items():
    auc, _ = within(X, y, run)
    R["E1"][f"S{s}_{k}"] = auc
    R["E6"][f"S{s}_{k}"] = [within(X, y, run, shuffle=True)[0] for _ in range(5)]
    R["E5"][f"S{s}_{k}"] = {int(t * 1000 / FS_DEC): within(X, y, run, t_max=t)[0] for t in LAT}
    print(f"S{s} sess{k} within AUC {auc:.3f}", flush=True)

# E2 cross-session + gate
for s in range(1, 7):
    for a, b in ((1, 2), (2, 1)):
        Xa, ya, _ = data[(s, a)]
        Xb, yb, _ = data[(s, b)]
        _, s_te, s_tr = fit_score(flat(Xa), ya, flat(Xb))
        R["E2"][f"S{s}_{a}to{b}"] = {"auc": roc_auc_score(yb, s_te), "days": DAYS[s],
                                     "gate": gate(s_tr, ya, s_te, yb)}
    print(f"S{s} cross-session AUC 1->2 {R['E2'][f'S{s}_1to2']['auc']:.3f}  2->1 {R['E2'][f'S{s}_2to1']['auc']:.3f}", flush=True)

# E3 recalibration: session-1 model + first k runs of session 2, tested on runs k..9 of session 2;
# compared with a session-2-only model trained on the same k runs.
for s in range(1, 7):
    X1, y1, _ = data[(s, 1)]
    X2, y2, r2 = data[(s, 2)]
    out = {}
    for kr in (0, 1, 2, 3, 5):
        te = r2 >= kr
        if kr == 0:
            _, sc, _ = fit_score(flat(X1), y1, flat(X2[te]))
            out[kr] = {"old+new": roc_auc_score(y2[te], sc), "new_only": None}
            continue
        tr = r2 < kr
        _, sc, _ = fit_score(np.vstack([flat(X1), flat(X2[tr])]), np.concatenate([y1, y2[tr]]), flat(X2[te]))
        _, sc2, _ = fit_score(flat(X2[tr]), y2[tr], flat(X2[te]))
        out[kr] = {"old+new": roc_auc_score(y2[te], sc), "new_only": roc_auc_score(y2[te], sc2)}
    R["E3"][f"S{s}"] = out

# E4 cross-subject (leave-one-subject-out) + gate
for s in range(1, 7):
    tr = [(t, k) for t in range(1, 7) if t != s for k in (1, 2)]
    Xtr = np.vstack([flat(data[x][0]) for x in tr]); ytr = np.concatenate([data[x][1] for x in tr])
    Xte = np.vstack([flat(data[(s, k)][0]) for k in (1, 2)]); yte = np.concatenate([data[(s, k)][1] for k in (1, 2)])
    _, s_te, s_tr = fit_score(Xtr, ytr, Xte)
    R["E4"][f"S{s}"] = {"auc": roc_auc_score(yte, s_te), "gate": gate(s_tr, ytr, s_te, yte)}
    print(f"S{s} cross-subject AUC {R['E4'][f'S{s}']['auc']:.3f}", flush=True)

# within-session gate (threshold from training folds is approximated by the session's own CV scores
# of the OTHER session's model is E2; here: gate on E1 using leave-one-run-out with train thresholds)
R["E1_gate"] = {}
for (s, k), (X, y, run) in data.items():
    flags = np.zeros(len(y), bool)
    for r in np.unique(run):
        te = run == r
        _, s_te, s_tr = fit_score(flat(X[~te]), y[~te], flat(X[te]))
        thr = np.quantile(s_tr[y[~te] == 1], 0.10)
        flags[te] = s_te >= thr
    tp = (flags & (y == 1)).sum()
    R["E1_gate"][f"S{s}_{k}"] = {"recall": tp / y.sum(), "review_load": flags.mean(),
                                  "precision": tp / max(1, flags.sum()),
                                  "false_flag_rate": (flags & (y == 0)).sum() / (y == 0).sum()}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


OUT.write_text(json.dumps(clean(R), indent=1))
print("wrote", OUT)
