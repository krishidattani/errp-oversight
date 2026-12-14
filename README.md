# The Brain Flags the Machine's Mistakes in 300 Milliseconds

Can a person's brain act as an oversight gate for an autonomous system? When someone watches a machine make a mistake, the brain produces an error-related potential (ErrP) within a few hundred milliseconds. This repo tests whether that signal can flag the actions most likely to be wrong, without a person reviewing every action, and how long a decoder for it stays useful.

**Paper:** [`paper/main.pdf`](paper/main.pdf) · Write-up: [achalalabs.com/research/errp](https://www.achalalabs.com/research/errp)

## Results

Reanalysis of a public EEG dataset: six participants watched a cursor that moved the wrong way on about 20% of steps (6,437 trials), in two sessions 50 to 643 days apart.

| Question | Result |
|---|---|
| Can EEG separate machine errors from correct actions? | Mean AUC **0.881** within a session (label-shuffled control: 0.493) |
| How fast? | Signal emerges about **300 ms** after the action, with causal filtering |
| As a gate | Catches **80.7%** of errors while flagging **33.2%** of actions (thresholds fixed on training data) |
| Does it last? | Trained in one session, tested weeks to years later: mean AUC **0.829**, very uneven across people |
| Cheapest fix | Old data plus one 3-minute block of new data: mean AUC **0.851**; old-plus-new beat starting over at every budget |

## Reproduce

Data: BNCI Horizon 2020 dataset 013-2015 (Chavarriaga & Millán, 2010), not redistributed here.

```bash
mkdir -p data && cd data
for s in 01 02 03 04 05 06; do for k in 1 2; do
  curl -O "http://bnci-horizon-2020.eu/database/data-sets/013-2015/Subject${s}_s${k}.mat"; done; done
cd ..
pip install numpy scipy scikit-learn matplotlib
python code/prep.py && python code/analyze.py && python code/gate.py && python code/figures.py
ERRP_CAUSAL=1 python code/prep.py && ERRP_CAUSAL=1 python code/analyze.py && ERRP_CAUSAL=1 python code/gate.py   # causal-filter variant
```

Every number in the paper comes from `results/*.json`, which these scripts regenerate.

## Limits

Six participants, noninvasive EEG, a simple cursor task and a linear classifier. This shows the signal exists and is usable as a gate in a lab setting; it does not show it works in real deployments.
