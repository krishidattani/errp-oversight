"""Oversight-gate operating points with thresholds chosen on OUT-OF-FOLD training scores.

For every evaluation, the alarm threshold is the score that reaches a target recall on
held-out folds of the TRAINING data (never on test data, never on in-sample scores).
Then we report, on the test data: recall of errors, review load (share of all actions
flagged), precision, and false-flag rate on correct actions.

  within   test = one run; train = other 9 runs; threshold from inner leave-one-run-out
  cross    test = other session; threshold from leave-one-run-out on training session
  subject  test = held-out subject; threshold from leave-one-subject-out on the other 5
"""
import json
from pathlib import Path

import numpy as np

import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_common import DATA, fit_score, flat

import os
OUT = Path(__file__).resolve().parent.parent / ("gate_results_causal.json" if os.environ.get("ERRP_CAUSAL") == "1" else "gate_results.json")
TARGETS = (0.5, 0.8, 0.9)


def oof_scores(Xs, ys, groups):
    s = np.zeros(len(ys))
    for g in np.unique(groups):
        te = groups == g
        _, st, _ = fit_score(Xs[~te], ys[~te], Xs[te])
        s[te] = st
    return s


def ops(test_scores, y_test, oof, y_train):
    out = {}
    for rt in TARGETS:
        thr = np.quantile(oof[y_train == 1], 1 - rt)
        f = test_scores >= thr
        tp = (f & (y_test == 1)).sum()
        out[str(rt)] = {"recall": tp / (y_test == 1).sum(), "review_load": f.mean(),
                        "precision": tp / max(1, f.sum()),
                        "false_flag_rate": (f & (y_test == 0)).sum() / (y_test == 0).sum()}
    return out


R = {"within": {}, "cross": {}, "subject": {}}
data = DATA

# within-session: concatenate per-run test decisions
for (s, k), (X, y, run) in data.items():
    F = flat(X)
    agg = {str(rt): np.zeros(len(y), bool) for rt in TARGETS}
    for r in np.unique(run):
        te = run == r
        tr = ~te
        oof = oof_scores(F[tr], y[tr], run[tr])
        _, st, _ = fit_score(F[tr], y[tr], F[te])
        for rt in TARGETS:
            agg[str(rt)][te] = st >= np.quantile(oof[y[tr] == 1], 1 - rt)
    res = {}
    for rt, f in agg.items():
        tp = (f & (y == 1)).sum()
        res[rt] = {"recall": tp / y.sum(), "review_load": f.mean(), "precision": tp / max(1, f.sum()),
                   "false_flag_rate": (f & (y == 0)).sum() / (y == 0).sum()}
    R["within"][f"S{s}_{k}"] = res
    print("within", s, k, {rt: round(v["recall"], 2) for rt, v in res.items()}, flush=True)

# cross-session
for s in range(1, 7):
    for a, b in ((1, 2), (2, 1)):
        Xa, ya, ra = data[(s, a)]
        Xb, yb, _ = data[(s, b)]
        oof = oof_scores(flat(Xa), ya, ra)
        _, st, _ = fit_score(flat(Xa), ya, flat(Xb))
        R["cross"][f"S{s}_{a}to{b}"] = ops(st, yb, oof, ya)

# cross-subject
for s in range(1, 7):
    tr = [(t, k) for t in range(1, 7) if t != s for k in (1, 2)]
    Xtr = np.vstack([flat(data[x][0]) for x in tr]); ytr = np.concatenate([data[x][1] for x in tr])
    gtr = np.concatenate([np.full(len(data[x][1]), x[0]) for x in tr])
    Xte = np.vstack([flat(data[(s, k)][0]) for k in (1, 2)]); yte = np.concatenate([data[(s, k)][1] for k in (1, 2)])
    oof = oof_scores(Xtr, ytr, gtr)
    _, st, _ = fit_score(Xtr, ytr, Xte)
    R["subject"][f"S{s}"] = ops(st, yte, oof, ytr)
    print("subject", s, flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


OUT.write_text(json.dumps(clean(R), indent=1))
for cond in R:
    for rt in TARGETS:
        v = [x[str(rt)] for x in R[cond].values()]
        print(cond, rt, {m: round(float(np.mean([z[m] for z in v])), 3) for m in v[0]})
