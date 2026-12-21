"""Supplementary Figure 5's data -- global alignment S_k at every k.

    python code/supp/supp5_global_k_prepare.py       # ~15 min

Figure 7d reads the global alignment at one ``k`` per system:

    S_k = ||U_k^T V_k||_F^2 / k,

the overlap of the leading ``k`` eigenvectors of ``G_in`` (``U_k``) and of
``G_out`` (``V_k``); 1 when the two spaces coincide, ``k/N`` on average for
two random ones. For a connectome ``k`` is the number of leading directions
carrying half of ``trace(G_out)``; for a trained network it is 10, the rank of
``G_out`` under a ten-unit readout. This sweeps ``k``:

    connectomes   each one's sample 0 (Figure 7a's cells; the worm and MICrONS
                  whole), on adjacency, observed and in the rewired graph
                  Figure 7a reads it against -- the same rewiring, rebuilt by
                  ``fig7/rewired.sample0`` -- for k = 1 .. N.
    networks      Figure 7d's four arms (linear, sigmoid and ReLU under
                  backpropagation, ReLU under DFA), the 128-unit layer at epoch
                  20, ten seeds each, for k = 1 .. 10: ``G_out`` has rank 10, so
                  past 10 its eigenvectors are an arbitrary basis of its null
                  space and S_k is not a reading.

For a whole curve one eigendecomposition per Gram is enough: with ``M`` the
squared overlaps ``(U^T V)^2``, ``S_k`` is the sum of the top-left ``k x k``
block of ``M`` over ``k``.

Writes ``processed/supp5/supp5.json``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code"),
                os.path.join(_ROOT, "code", "simulations", "connectome")]

from lib import connectome as C                                   # noqa: E402
from lib.alignment import incoming                                # noqa: E402
import null_spread as NS                                          # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "rewired", os.path.join(_ROOT, "code", "fig7", "rewired.py"))
RW = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RW)

OUT_DIR = os.path.join(_ROOT, "processed", "supp5")
OUT = os.path.join(OUT_DIR, "supp5.json")
#: Figure 7d's network arms: (label, activation, rule suffix).
ARMS = (("linear", "identity", ""), ("sigmoid", "sigmoid", ""),
        ("ReLU", "relu", ""), ("ReLU +DFA", "relu", "-eprop-deriv"))
SEEDS, EPOCH, RANK = tuple(range(10)), 20, 10
#: Where a connectome's curve is stored: every k up to 100, then 200 points
#: evenly spaced in log k, so a log axis has no gaps and the file stays small.
N_LOG = 200


def s_curve(G_in, G_out):
    """S_k for k = 1 .. N, from one eigendecomposition of each Gram."""
    _, U = NS.eig_desc(G_in)
    _, V = NS.eig_desc(G_out)
    M = (U.T @ V) ** 2
    cum = M.cumsum(0).cumsum(1)
    k = np.arange(1, len(M) + 1)
    return cum[k - 1, k - 1] / k


def ks_for(N):
    lo = np.arange(1, min(N, 100) + 1)
    hi = np.unique(np.round(np.geomspace(100, N, N_LOG)).astype(int))
    return np.unique(np.r_[lo, hi])


def connectomes():
    out = {}
    for key, load in RW.JOBS:
        pre, post, wt, n, name, allow = load()
        sel, p2, q2 = RW.sample0(pre, post, n, name, allow)
        N = len(sel)
        ones = np.ones(len(pre))
        Gi, Go = C.grams(pre, post, ones, n, sel)
        obs = s_curve(Gi, Go)
        k_half = NS.half_k(Go, N)
        del Gi, Go
        Gi, Go = C.grams(p2, q2, np.ones(len(p2)), n, sel)
        rew = s_curve(Gi, Go)
        del Gi, Go
        ks = ks_for(N)
        out[key] = {"name": name, "N": int(N), "k_half": int(k_half),
                    "k": ks.tolist(), "observed": obs[ks - 1].tolist(),
                    "rewired": rew[ks - 1].tolist(),
                    "at_k_half": [float(obs[k_half - 1]),
                                  float(rew[k_half - 1])]}
        print(f"{key}: N {N}, k_half {k_half}, S at k_half "
              f"{obs[k_half - 1]:.3f} observed / {rew[k_half - 1]:.3f} "
              f"rewired", flush=True)
    return out


def networks():
    out = {}
    for label, act, rule in ARMS:
        curves = []
        for s in SEEDS:
            tag = f"512_128-{act}-origin-rnd-s{s}-e20{rule}"
            rec = torch.load(os.path.join(_ROOT, "runs", "mlp", tag,
                                          "training.pth"),
                             map_location="cpu", weights_only=False)
            sd = rec["checkpoints"][list(rec["epochs"]).index(EPOCH)]
            #: The extended incoming matrix [W | b], as Figure 7d reads it.
            W1 = incoming(sd, 1).numpy()
            W2 = sd["layers.2.weight"].double().numpy()
            curves.append(s_curve(W1 @ W1.T, W2.T @ W2)[:RANK])
        c = np.array(curves)
        out[label] = {"N": int(W1.shape[0]), "k": list(range(1, RANK + 1)),
                      "mean": c.mean(0).tolist(),
                      "sd": c.std(0, ddof=1).tolist()}
        print(f"{label}: S_10 {c[:, -1].mean():.3f} +- "
              f"{c[:, -1].std(ddof=1):.3f}", flush=True)
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"networks": networks(), "connectomes": connectomes()}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
