"""Supplementary Figure 6b and c's data -- each fly's first and second order
(FlyWire at five synapses, the male CNS at nine), observed and under each
baseline, cell by cell and pair by pair.

    python code/supp/supp6_rewired_block_prepare.py
    python code/supp/supp6_scatter_prepare.py         # ~10 min

Each baseline's draw 0, rebuilt exactly, so every scatter is one of the
draws its panel above averages over:

    first order   log(1 + in-degree) against log(1 + out-degree) over every
                  neuron: observed, Figure 7a's random axonal shuffle
                  (``fig7/prepare_whole.py``'s draw, which follows the
                  matched one in its stream) and the shuffle within each
                  stratum (``supp6_baselines_prepare.axon_baselines``).
    second order  the adjacency Grams' entries over every pair of
                  ``null_spread``'s sample 0: observed, and its outputs
                  rewired on every rung with its inputs kept
                  (``supp/supp6_rewired_block_prepare.task``).

Every cell and every pair is stored, so the scatters show all the points each
reading is on, and each reading is checked against the value its panel
stores.

Writes ``processed/supp6/supp6_scatter_<fly>.npz`` and ``.json``.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import pearsonr

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code"),
                os.path.join(_ROOT, "code", "simulations", "connectome")]

from lib import connectome as C                                   # noqa: E402
import null_spread as NS                                          # noqa: E402
from supp import supp6_rewired_block_prepare as RB                      # noqa: E402

ANA = os.path.join(_ROOT, "processed")
OUT = os.path.join(ANA, "supp6")
JOBS = (("flywire", lambda: C.load_flywire(C.FLY)),
        ("malecns", lambda: C.load_malecns(C.MALECNS)))
SCHEMES = ("neuropil", "transmitter", "type")


def first_order(pre, post, n, name, whole, key, allow):
    """Observed and draw 0 of every axonal shuffle."""
    sel = NS.population(name, n, allow)
    indeg = np.bincount(post, minlength=n)[sel]
    outdeg = np.bincount(pre, minlength=n)[sel]
    out = {"obs": outdeg}
    #: Figure 7a's draw 0 is the second from its stream: the matched shuffle
    #: (``type``) is drawn first.
    ax = np.random.default_rng(NS.AXON_SEED)
    C.shuffle_within(outdeg, C.matched_strata(name)[sel], ax)
    out["any"] = ax.permutation(outdeg)
    for k in SCHEMES:
        out[k] = C.shuffle_within(outdeg, C.matched_strata(name, k)[sel],
                                  np.random.default_rng(NS.AXON_SEED))
    r = {t: NS.r1(indeg, v) for t, v in out.items()}
    r["check_any"] = whole[key]["first_order"]["baseline"][0]
    return indeg, out, r


def second_order(pre, post, n, name, blk, allow):
    """Observed and draw 0 of every output-side rewiring, on every pair."""
    cand = NS.population(name, n, allow)
    sel = np.sort(np.random.default_rng(0).choice(cand, NS.SEL, replace=False))
    iu = np.triu_indices(len(sel), 1)
    st = C.null_strata(pre, post, name)
    export = None if st is None else st.astype(np.int64)
    runs = [("obs", pre, post)]
    for i, k in enumerate(RB.SCHEMES):
        strata = None if k == "any" else C.edge_strata(name, pre, post, k)
        p, q2, _, _ = NS.rewire_outputs(pre, post, n, sel,
                                        np.random.default_rng([RB.SEED, i]),
                                        export, strata)
        runs.append((k, p, q2))
    xy, r = {}, {}
    for t, p, q in runs:
        Gi, Go = C.grams(p, q, np.ones(len(p)), n, sel)
        x, y = Gi[iu], Go[iu]
        del Gi, Go
        lx, ly = np.log1p(x), np.log1p(y)
        share = (x > 0) & (y > 0)
        r[t] = float(pearsonr(lx, ly).statistic)
        r[f"graded_{t}"] = float(pearsonr(lx[share], ly[share]).statistic)
        xy[t] = (x, y)
    #: Each against the draw its panel stores.
    for t in RB.SCHEMES:
        r[f"check_{t}"] = blk["r2"][t]["baseline"][0]
        r[f"check_graded_{t}"] = blk["graded"][t]["baseline"][0]
    r["check_obs"] = blk["r2"]["any"]["observed"][0]
    return xy, r


def main():
    whole = json.load(open(os.path.join(ANA, "fig7", "fig7_whole.json")))[
        "connectome"]
    blocks = json.load(open(os.path.join(ANA, "supp6",
                                         "supp6_rewired_block.json")))[
        "connectome"]
    os.makedirs(OUT, exist_ok=True)
    for key, load in JOBS:
        pre, post, _, n, name, allow = load()
        indeg, outs, r1 = first_order(pre, post, n, name, whole, key, allow)
        xy, r2 = second_order(pre, post, n, name, blocks[key], allow)
        arrays = {"indeg": indeg.astype(np.int32)}
        arrays.update({f"outdeg_{t}": v.astype(np.int32)
                       for t, v in outs.items()})
        #: About eight million pairs per graph: small counts, mostly zero.
        big = max(max(x.max(), y.max()) for x, y in xy.values())
        dt = np.uint16 if big <= np.iinfo(np.uint16).max else np.int32
        for t, (x, y) in xy.items():
            arrays[f"gin_{t}"] = np.asarray(x, dt)
            arrays[f"gout_{t}"] = np.asarray(y, dt)
        stem = os.path.join(OUT, f"supp6_scatter_{key}")
        #: The share does not always truncate a file it rewrites.
        for f in (stem + ".npz", stem + ".json"):
            if os.path.exists(f):
                os.remove(f)
        np.savez_compressed(stem + ".npz", **arrays)
        res = {"key": key, "name": name, "n_cells": int(len(indeg)),
               "n_pairs": int(len(xy["obs"][0])), "first_order": r1,
               "second_order": r2}
        json.dump(res, open(stem + ".json", "w"), indent=1)
        for panel, r in (("first order", r1), ("second order", r2)):
            print(name, panel, {k: round(v, 4) for k, v in r.items()},
                  flush=True)
        print("wrote", stem + ".{npz,json}", flush=True)


if __name__ == "__main__":
    main()
