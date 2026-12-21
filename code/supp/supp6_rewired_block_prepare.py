"""The second order against graphs rewired on the output side only
(Supplementary Figure 6a).

    python code/supp/supp6_rewired_block_prepare.py      # ~20 min; resumable

Each of ``null_spread``'s samples keeps its inputs: every edge into a sample
cell, from outside or from another sample cell, stays, so ``G_in`` is the
observed one exactly and so are the pairs that share an input. Only the
sample's edges to the rest of the graph are rewired: their targets are dealt
out again at random among the sample cells, so every cell keeps its
out-degree and every outside target its in-degree from the sample. Under
both sides rewired, as Figure 7a's baseline is, the pairs that share a
partner differ between the observed and the rewired graph, and a reading on
them compares different pairs.

The ladder confines the deal to blocks of (source label, target label)
(``lib.connectome.edge_strata``), so each cell also keeps its number of
output edges to every label (``null_spread.rewire_outputs``, Figure 7a's
rewiring on the rung ``any``):

    any          no label: only the degrees.
    neuropil     the source's output neuropil, the target's input neuropil.
    transmitter  each cell's predicted transmitter.
    type         the neuropils crossed with the transmitters.

A deal can join a pair twice; each such edge then trades its target with
another edge of its block (``lib.connectome.block_shuffle``), so the graph
stays simple and every count exact. A few per draw sit in blocks with no
trade left and stay duplicates; the most in any draw is stored as ``left``.

Two readings, each on log(1 + G):

    r2      over every pair of the sample, zeros too (Figure 7a's).
    graded  over the pairs sharing a partner on both sides: how much they
            share, not whether. The pairs sharing an input are the same in
            the observed and every rewired graph; those also sharing an
            output are not, and that is r2's binary half.

The flies only, on their thresholded graphs (FlyWire five synapses, the male
CNS nine), on ``null_spread``'s samples of every neuron
(``null_spread.population``, no degree filter) with its sample seeds, so each
baseline is paired with the very sample ``null_spread`` reads. The share of
output edges a rewiring moved is stored beside it.

Writes ``processed/supp6/supp6_rewired_block.json``; a connectome already
in it is skipped.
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
from scipy.stats import pearsonr                                  # noqa: E402

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from lib import connectome as C                                   # noqa: E402

sys.path.insert(0, os.path.join(_ROOT, "code", "simulations", "connectome"))
import null_spread as NS                                          # noqa: E402

OUT = os.path.join(_ROOT, "processed", "supp6", "supp6_rewired_block.json")
N_SAMPLE = 200
SCHEMES = ("any", "neuropil", "transmitter", "type")
READINGS = ("r2", "graded")
#: Its own seeds, apart from every other baseline's.
SEED = 4_000_000

G = {}


def _init(state):
    G.update(state)


def readings(pre, post, n, sel, iu):
    """``r2`` and ``graded`` on the graph (pre, post) over ``sel``."""
    Gi, Go = C.grams(pre, post, np.ones(len(pre)), n, sel)
    x, y = np.log1p(Gi[iu]), np.log1p(Go[iu])
    del Gi, Go
    share = (x > 0) & (y > 0)
    return {"r2": float(pearsonr(x, y).statistic),
            "graded": float(pearsonr(x[share], y[share]).statistic)}


def task(s):
    pre, post, n, cand = G["pre"], G["post"], G["n"], G["cand"]
    sel = np.sort(np.random.default_rng(s).choice(cand, G["N"], replace=False))
    iu = np.triu_indices(len(sel), 1)
    res = {"obs": readings(pre, post, n, sel, iu)}
    for i, k in enumerate(SCHEMES):
        p, q2, moved, left = NS.rewire_outputs(
            pre, post, n, sel, np.random.default_rng([SEED + s, i]),
            G["export"], G["strata"][k])
        res[k] = readings(p, q2, n, sel, iu)
        res[k].update(moved=moved, left=left)
    return s, res


def measure(pre, post, n, name, allow, workers):
    t0 = time.time()
    cand = NS.population(name, n, allow)
    N = min(NS.SEL, len(cand))
    st = C.null_strata(pre, post, name)
    state = dict(pre=pre, post=post, n=n, cand=cand, N=N,
                 strata={k: None if k == "any" else
                         C.edge_strata(name, pre, post, k) for k in SCHEMES},
                 export=None if st is None else st.astype(np.int64))
    print(f"{name}: {len(cand):,} cells, {N:,} per sample, "
          f"{N_SAMPLE} samples", flush=True)
    rows = {}
    with get_context("spawn").Pool(workers, initializer=_init,
                                   initargs=(state,)) as pool:
        for i, (s, res) in enumerate(pool.imap_unordered(task,
                                                         range(N_SAMPLE))):
            rows[s] = res
            if (i + 1) % (N_SAMPLE // 10) == 0:
                print(f"  {i + 1}/{N_SAMPLE}  {time.time() - t0:.0f} s",
                      flush=True)
    out = {"name": name, "n_usable": int(len(cand)), "n_panel": int(N),
           "whole": False, "n_sample": N_SAMPLE}
    for r in READINGS:
        obs = [rows[s]["obs"][r] for s in range(N_SAMPLE)]
        out[r] = {}
        for k in SCHEMES:
            out[r][k] = dict(
                NS.test(obs, [rows[s][k][r] for s in range(N_SAMPLE)]),
                moved=float(np.mean([rows[s][k]["moved"]
                                     for s in range(N_SAMPLE)])),
                left=int(max(rows[s][k]["left"] for s in range(N_SAMPLE))))
            t = out[r][k]
            print(f"  {r:<7} {k:<12} {t['mean']:+.4f}   rewired "
                  f"{t['base_mean']:+.4f} +- {t['base_sd']:.4f}   outputs "
                  f"moved {t['moved']:.2f}   unplaced (max) {t['left']}",
                  flush=True)
    out["seconds"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    out.setdefault("connectome", {})
    jobs = (("flywire", lambda: C.load_flywire(C.FLY)),
            ("malecns", lambda: C.load_malecns(C.MALECNS)))
    for key, load in jobs:
        if key in out["connectome"]:
            print(f"{key}: done already", flush=True)
            continue
        pre, post, _, n, name, allow = load()
        out["connectome"][key] = measure(pre, post, n, name, allow, a.workers)
        json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
