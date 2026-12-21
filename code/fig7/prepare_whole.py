"""Figure 7a's reciprocity and first order, read on the whole population.

    python code/fig7/prepare_whole.py      # ~20 min, resumable

Only the second order needs samples of cells: its Grams are N x N. Reciprocity
(phi over the population's own block of A) and the first order (log in-degree
against log out-degree) cost little at any N, so they are read once on the
whole population -- both on every neuron -- against ``N_BASE`` baselines built
on that population. The readings and baselines are ``null_spread``'s, by its
own functions (``simulations/connectome/null_spread``) with the sample set to
the whole population and the same seeds.

    reciprocity   against the shuffled graph on the population's block.
    first order   against the RANDOM AXONAL SHUFFLE: every cell keeps its
                  dendrite (in-degree) and takes the axon (out-degree) of
                  another cell of the population, which says only that the
                  reading is not 0. ``first_order_matched`` keeps the shuffle
                  within the cell's own type and region
                  (``lib.connectome.matched_strata``) beside it; the
                  flies' full ladder is Supplementary Figure 6's.

Both are read on every neuron, with no degree filter (``null_spread.population``):
Lin et al. 2024's population for reciprocity, and the first order on the same
cells.

Writes ``processed/fig7/fig7_whole.json``. A population already in the
file is skipped, so an interrupted run resumes.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                   # noqa: E402
import json                                                       # noqa: E402
import sys                                                        # noqa: E402
import time                                                       # noqa: E402
from multiprocessing import get_context                           # noqa: E402

import numpy as np                                                # noqa: E402

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from lib import connectome as C                                   # noqa: E402

#: ``null_spread`` is imported by name, not from its path: the worker pool
#: spawns, and a spawned worker re-imports the module its functions live in.
sys.path.insert(0, os.path.join(_ROOT, "code", "simulations", "connectome"))
import null_spread as NS                                          # noqa: E402

OUT = os.path.join(_ROOT, "processed", "fig7", "fig7_whole.json")
N_BASE = 200

#: The graph and population, as each worker holds it.
G = {}


def _init(state):
    G.update(state)


def baseline(s):
    """Baseline s: reciprocity's shuffled graph as ``null_spread.task`` draws
    it, from its seed; the matched and unmatched axonal shuffles from their
    own, the matched one first (``supp/supp6_scatter_prepare.py`` rebuilds
    draw 0 in that order)."""
    kr, indeg, outdeg = G["kr"], G["indeg"], G["outdeg"]
    rng = np.random.default_rng(1_000_000 + s)
    si, sj = NS.shuffled_block(G["m_block"], kr, rng)
    ax = np.random.default_rng(NS.AXON_SEED + s)
    return (s, NS.phi_local(si, sj, kr),
            NS.r1_axon(indeg, outdeg, ax, G["strata"]),
            NS.r1_axon(indeg, outdeg, ax))


def strata_summary(strata):
    """How much room the matched shuffle has: the strata over the population,
    and the share of its cells with at least one other cell in their own."""
    _, inv, size = np.unique(strata, return_inverse=True, return_counts=True)
    return {"n_strata": int(len(size)),
            "frac_cells_shared": float((size[inv] >= 2).mean()),
            "median_stratum": float(np.median(size[inv]))}


def measure(pre, post, n, name, allow, workers, strata):
    """``strata`` is :func:`lib.connectome.matched_strata` over the graph's
    nodes; it is passed in rather than looked up because a class of cells is
    read under its own name, which no loader registered."""
    t0 = time.time()
    indeg = np.bincount(post, minlength=n)
    outdeg = np.bincount(pre, minlength=n)
    #: Both readings on every neuron (``null_spread.population``), with no degree
    #: filter: a cell's degrees are what the first order reads, so a cell
    #: with few partners on one side is data, not noise to drop.
    sel = NS.population(name, n, allow)
    k = len(sel)
    bi, bj = NS.block(pre, post, n, sel)
    recip = NS.phi_local(bi, bj, k)
    r1 = NS.r1(indeg[sel], outdeg[sel])
    state = dict(kr=k, m_block=len(bi), indeg=indeg[sel],
                 outdeg=outdeg[sel], strata=strata[sel])
    print(f"{name}: {k:,} cells, read whole, {N_BASE} baselines", flush=True)
    rows = {}
    with get_context("spawn").Pool(workers, initializer=_init,
                                   initargs=(state,)) as pool:
        for s, *res in pool.imap_unordered(baseline, range(N_BASE)):
            rows[s] = res
    base_r, base_m, base_1 = ([rows[s][i] for s in range(N_BASE)]
                              for i in range(3))
    #: ``first_order`` is read against the axon shuffled over every cell,
    #: Figure 7a's baseline. The shuffle within matched types and regions
    #: is kept beside it, ``first_order_matched``.
    out = {"name": name, "n_usable": int(k), "n_panel": int(k), "whole": True,
           "n_sample": N_BASE, "n_recip": int(k),
           "reciprocity": NS.test([recip] * N_BASE, base_r),
           "first_order": NS.test([r1] * N_BASE, base_1),
           "first_order_matched": NS.test([r1] * N_BASE, base_m),
           "matched_strata": strata_summary(strata[sel]),
           "seconds": time.time() - t0}
    for key in ("reciprocity", "first_order", "first_order_matched"):
        t = out[key]
        print(f"  {key:<12} {t['mean']:+.4f}   baseline {t['base_mean']:+.4f}"
              f" +- {t['base_sd']:.4f}", flush=True)
    print(f"  ({out['seconds']:.0f} s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    out.setdefault("connectome", {})
    jobs = (("celegans", C.load_celegans),
            ("celegans_male", lambda: C.load_celegans("male")),
            ("microns", lambda: C.load_microns(C.MICRONS)),
            ("flywire", lambda: C.load_flywire(C.FLY)),
            ("malecns", lambda: C.load_malecns(C.MALECNS)))
    for key, load in jobs:
        if key in out["connectome"]:
            print(f"{key}: done already", flush=True)
            continue
        pre, post, _, n, name, allow = load()
        out["connectome"][key] = measure(pre, post, n, name, allow, a.workers,
                                         C.matched_strata(name))
        json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
