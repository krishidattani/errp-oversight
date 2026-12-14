"""Epoch the Chavarriaga & Millan (2010) ErrP monitoring dataset (BNCI 013-2015).

Events (bitwise, per the dataset description): 5 and 10 = cursor moved toward the
target (correct); 6 and 9 = cursor moved away (error). Other codes mark target
onsets only and are ignored.

Pipeline per run: zero-phase Butterworth band-pass 1-10 Hz on the continuous signal,
common average reference, epoch 0-800 ms after each movement event, decimate
512 Hz -> 32 Hz. Output: one .npz per subject/session with X (trials x ch x time),
y (1 = error), run index.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import os
from scipy.signal import butter, sosfilt, sosfiltfilt
CAUSAL = os.environ.get("ERRP_CAUSAL") == "1"

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = Path(__file__).resolve().parent.parent / ("epochs_causal" if os.environ.get("ERRP_CAUSAL") == "1" else "epochs")
OUT.mkdir(exist_ok=True)
FS = 512
DEC = 16                     # 512 -> 32 Hz
TMIN, TMAX = 0.0, 0.8
SOS = butter(4, [1, 10], btype="band", fs=FS, output="sos")
CORRECT, ERROR = {5, 10}, {6, 9}


def epoch_file(subj: int, sess: int):
    m = sio.loadmat(DATA / f"Subject{subj:02d}_s{sess}.mat", squeeze_me=True, struct_as_record=False)
    Xs, ys, runs = [], [], []
    labels = None
    for r_i, run in enumerate(np.atleast_1d(m["run"])):
        eeg = np.asarray(run.eeg, dtype=np.float64)          # samples x 64
        labels = [str(l) for l in run.header.Label][: eeg.shape[1]]
        assert int(run.header.SampleRate) == FS
        x = sosfilt(SOS, eeg, axis=0) if CAUSAL else sosfiltfilt(SOS, eeg, axis=0)   # causal = usable in real time
        x = x - x.mean(axis=1, keepdims=True)                 # common average reference
        pos = np.asarray(run.header.EVENT.POS, dtype=int)
        typ = np.asarray(run.header.EVENT.TYP, dtype=int)
        a, b = int(TMIN * FS), int(TMAX * FS)
        for p, t in zip(pos, typ):
            if t not in CORRECT | ERROR or p + b > len(x):
                continue
            ep = x[p + a : p + b : DEC].T                     # ch x time
            Xs.append(ep.astype(np.float32))
            ys.append(1 if t in ERROR else 0)
            runs.append(r_i)
    X, y, runs = np.stack(Xs), np.array(ys), np.array(runs)
    np.savez_compressed(OUT / f"s{subj}_sess{sess}.npz", X=X, y=y, run=runs, labels=np.array(labels))
    return X.shape, int(y.sum()), len(y)


if __name__ == "__main__":
    for s in range(1, 7):
        for k in (1, 2):
            shape, n_err, n = epoch_file(s, k)
            print(f"S{s} sess{k}: X{shape} errors {n_err}/{n} ({n_err / n:.1%})", flush=True)
