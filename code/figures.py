"""Figures from results.json (no recomputation)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
import os
R = json.loads((ROOT / ("results_causal.json" if os.environ.get("ERRP_CAUSAL") == "1" else "results.json")).read_text())
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})

# Fig 1: latency
ts = list(R["E5"]["S1_1"].keys())
M = np.array([[R["E5"][k][t] for t in ts] for k in R["E5"]])
x = [int(t) for t in ts]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
for row in M:
    ax.plot(x, row, color="0.75", lw=0.7)
ax.plot(x, M.mean(0), color="#1f4e9a", lw=2, marker="o", ms=3, label="mean (12 sessions)")
sh = [v for vs in R["E6"].values() for v in vs]
ax.axhspan(min(sh), max(sh), color="#d33", alpha=0.12, label="label-shuffled range")
ax.set_xlabel("signal used after the machine's action (ms)"); ax.set_ylabel("AUC (error vs. correct)")
ax.set_ylim(0.3, 1.0); ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(ROOT / "paper/fig_latency.pdf")

# Fig 2: recalibration
ks = ["0", "1", "2", "3", "5"]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
old = np.array([[R["E3"][f"S{s}"][k]["old+new"] for k in ks] for s in range(1, 7)])
new = np.array([[R["E3"][f"S{s}"][k]["new_only"] for k in ks[1:]] for s in range(1, 7)])
kx = [int(k) for k in ks]
ax.plot(kx, old.mean(0), color="#1f4e9a", lw=2, marker="o", ms=3, label="old session + new blocks")
ax.plot(kx[1:], new.mean(0), color="#c27c0e", lw=2, marker="s", ms=3, label="new blocks only")
ax.plot(kx, old[5], color="#1f4e9a", lw=1, ls="--", label="old + new, S6 (643 days)")
ax.set_xlabel("new-session blocks added (~3 min each)"); ax.set_ylabel("AUC on remaining blocks")
ax.set_xticks(kx); ax.set_ylim(0.5, 1.0); ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(ROOT / "paper/fig_recal.pdf")
print("ok")
