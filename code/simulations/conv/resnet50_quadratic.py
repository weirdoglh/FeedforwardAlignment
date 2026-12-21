"""The ResNet-50 channel populations, read in the QUADRATIC form.

``resnet50_cosine.py`` stores ``r_q`` for every population but only one ``z``,
and that z is built on the *cosine* Gram: :func:`null_z` there permutes neuron labels of a
cosine similarity matrix. The manuscript reports the quadratic reading
throughout (Figures 2-7), so its significance has to be measured against a null
of the same statistic rather than borrowed from a different one.

Nothing else changes. The same 32 within-block channel populations, the same
BatchNorm-folded weights, the same matched untrained control and the same
centre-tap locality control; only the Gram is ``W W^T`` instead of the cosine
of the same rows, and the permutation null is recomputed to match.

    python code/simulations/conv/resnet50_quadratic.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from lib.config import processed_json
from lib.conv import (centre_tap, hf_resnet_pairs, load_state,
                      population_from_weights, untrained_like)

ROOT = _ROOT

CHECKPOINT = os.path.join(ROOT, "data", "resnet50", "model.safetensors")
OUT = processed_json("fig5", "resnet50_quadratic")
#: Enough permutations that the smallest attainable p, 1/(N_NULL + 1), clears
#: Holm's first threshold over the 32 populations, 0.05/32 = 0.0016; 200
#: draws could not: their floor, 0.005, is three times that.
N_NULL = 9999
#: The level Figure 5c counts at (``fig5/prepare_c.py`` recounts).
ALPHA = 0.01


def upper(M):
    """Strict upper triangle -- each unordered pair once, diagonal excluded."""
    return M[np.triu_indices(M.shape[0], 1)]


def _standardised(G):
    """``G`` with its off-diagonal entries z-scored and its diagonal zeroed."""
    h = G.shape[0]
    u = upper(G)
    S = (G - u.mean()) / u.std()
    S[np.diag_indices(h)] = 0.0
    return S


def r_and_p(W_pre, W_post, n=N_NULL, seed=0):
    """Quadratic alignment of one population, and its Mantel permutation p.

    ``G_in = W_pre W_pre^T`` and ``G_out = W_post^T W_post`` over the same
    channels; the null relabels the channels of one side, which destroys the
    pairing while keeping both similarity structures exactly -- the Mantel
    test. ``p`` is the exact two-sided permutation p,
    ``(1 + #{|r_null| >= |r|}) / (n + 1)``, which needs no assumption about
    the null's shape.

    A relabelling permutes the off-diagonal pairs but not their values, so
    their mean and sd are fixed and each null r is one inner product of the
    two pre-standardised Grams.
    """
    G_in = np.asarray(W_pre, dtype=np.float64) @ np.asarray(W_pre, dtype=np.float64).T
    Wp = np.asarray(W_post, dtype=np.float64).T
    G_out = Wp @ Wp.T
    h = G_in.shape[0]
    X, Y = _standardised(G_in), _standardised(G_out)
    m = h * (h - 1)                  # both triangles, each pair counted twice
    r = float((X * Y).sum() / m)
    rng = np.random.default_rng(seed)
    null = np.array([(X * Y[np.ix_(p, p)]).sum() / m
                     for p in (rng.permutation(h) for _ in range(n))])
    p = (1 + int((np.abs(null) >= abs(r) - 1e-12).sum())) / (n + 1)
    return r, float(p), float((r - null.mean()) / null.std()), float(null.std())


def holm(ps):
    """Holm-adjusted p-values, in the order given."""
    ps = np.asarray(ps, float)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    if not os.path.exists(CHECKPOINT):
        sys.exit(f"No ResNet checkpoint at {CHECKPOINT}.")
    state = load_state(CHECKPOINT)
    pairs = hf_resnet_pairs(state)
    print(f"{len(pairs)} channel populations "
          f"({len(pairs) // 2} bottleneck blocks)", flush=True)

    variants = {
        "trained": pairs,
        "untrained": untrained_like(pairs, 0),
        "centre_tap": centre_tap(pairs),
        "centre_tap_untrained": centre_tap(untrained_like(pairs, 0)),
    }
    out = {"checkpoint": "data/resnet50/model.safetensors", "n_null": N_NULL, "test":
           "two-sided Mantel permutation test, Holm over the populations",
           "n_populations": len(pairs), "form": "quadratic"}
    for name, qs in variants.items():
        rows = []
        for q in qs:
            W_pre, W_post = population_from_weights(q["W_pre"], q["W_post"],
                                                    q.get("gain"))
            r, p, z, sd = r_and_p(W_pre, W_post)
            rows.append({"name": q.get("name"), "stage": q.get("stage"),
                         "channels": int(W_pre.shape[0]),
                         "r_q": r, "p_q_raw": p, "z_q": z, "null_sd_q": sd})
        #: Holm over the 32 populations of one variant -- one family each.
        for x, a in zip(rows, holm([x["p_q_raw"] for x in rows])):
            x["p_q"] = float(a)
        out[name] = rows
        #: Aligned: significant AND positive. A significant negative reading
        #: is counted apart, so it cannot pass for alignment.
        out[f"n_sig_{name}"] = int(sum(x["p_q"] < ALPHA and x["r_q"] > 0
                                       for x in rows))
        out[f"n_sig_neg_{name}"] = int(sum(x["p_q"] < ALPHA and x["r_q"] < 0
                                           for x in rows))
        print(f"{name:<22} {out[f'n_sig_{name}']}/{len(rows)} aligned, "
              f"{out[f'n_sig_neg_{name}']} anti-aligned (Holm p < {ALPHA})"
              f"   median r_q {np.median([x['r_q'] for x in rows]):+.3f}",
              flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
