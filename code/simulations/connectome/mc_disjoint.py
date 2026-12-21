"""The flies' sampled readings tested sample by sample.

    python code/simulations/connectome/mc_disjoint.py --flywire --malecns

A paired t over many random samples of one connectome, each against one
rewiring of itself, answers whether the mean over subsamples of that
connectome differs from its baseline, and any nonzero difference reaches any
p given enough samples. So each sample gets its own Monte Carlo test
instead. The cells are permuted once (``default_rng(PERM_SEED)``) and cut into ``N_SAMPLE`` = 25 DISJOINT samples of
4,000 cells; each sample's readings are set against ``B`` = 200 rewirings of
that sample, and its p is ``lib.stats.difference_test``'s for a reading read
whole, two-sided:

    p = (1 + #{|b_i - mean(b)| >= |obs - mean(b)|}) / (B + 1),

floor 1/201 = 0.005, level 0.01, as for the worms and MICrONS.

The rewirings are Supplementary Figure 6's ladder (``null_spread
.rewire_outputs``): each sample's inputs kept, its output edges to the rest of
the graph dealt out again among its cells within blocks of

    any          one block: only the degrees (Figure 7a's rewiring).
    neuropil     (source's output neuropil, target's input neuropil).
    transmitter  (source's transmitter, target's transmitter).
    type         the neuropils crossed with the transmitters.

``lib.connectome.edge_strata`` has no ``any``: it is ``None`` here, as in
``supp/supp6_rewired_block_prepare.py``.

Readings on every sample, observed and on every rewiring (Pearson on
log(1 + G)):

    r2            every pair (Figure 7a's second order, Supp. Fig. 7a).
    graded_in     the pairs sharing at least one input (``null_spread.graded``).
    graded_both   the pairs sharing a partner on both sides (rho_share,
                  ``supp6_rewired_block_prepare.readings``).
    global        the eigenspace overlap at the sample's half-mass k, on the
                  ``any`` rewiring only.

Figure 7a marks ``r2`` (``fig7/prepare.py``), Supplementary Figure 6 ``r2``
and ``graded_both`` (``supp/supp6_baselines_prepare.py``).

The rewiring keeps every input, so G_in is the observed one in every draw and
only G_out is rebuilt.

Writes ``processed/fig7/mc_disjoint.json``; a connectome
already in it is skipped.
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
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code"),
                os.path.join(_ROOT, "code", "simulations", "connectome")]

from lib import connectome as C                                   # noqa: E402
from lib.config import processed_json                              # noqa: E402
import null_spread as NS                                          # noqa: E402

OUT = processed_json("fig7", "mc_disjoint")
N_SAMPLE, B = 25, 200
SCHEMES = ("any", "neuropil", "transmitter", "type")
READINGS = ("r2", "graded_in", "graded_both")
#: Its own seeds, apart from every other baseline's.
PERM_SEED, SEED = 6_000_000, 7_000_000
#: The level each sample is tested at (``lib.stats.ALPHA``).
ALPHA = 0.01
JOBS = {"flywire": lambda: C.load_flywire(C.FLY),
        "malecns": lambda: C.load_malecns(C.MALECNS)}

G = {}


def _init(state):
    G.update(state)


def samples(cand):
    """``N_SAMPLE`` disjoint samples of ``NS.SEL`` cells, each sorted."""
    perm = np.random.default_rng(PERM_SEED).permutation(cand)
    return [np.sort(perm[i * NS.SEL:(i + 1) * NS.SEL])
            for i in range(N_SAMPLE)]


def readings(xin, go, iu):
    """The three local readings from log(1 + G_in) over the pairs and
    G_out."""
    y = np.log1p(go[iu])
    sin = xin > 0
    both = sin & (y > 0)
    return {"r2": float(pearsonr(xin, y).statistic),
            "graded_in": float(pearsonr(xin[sin], y[sin]).statistic),
            "graded_both": float(pearsonr(xin[both], y[both]).statistic)}


def task(job):
    """One sample and one scheme: the observed readings (scheme ``any``
    only) and ``B`` rewirings."""
    s, j = job
    scheme = SCHEMES[j]
    pre, post, n = G["pre"], G["post"], G["n"]
    sel = G["samples"][s]
    k = len(sel)
    iu = np.triu_indices(k, 1)
    gi, go = C.grams(pre, post, np.ones(len(pre)), n, sel)
    xin = np.log1p(gi[iu])
    res = {"s": s, "scheme": scheme}
    glob = scheme == "any"
    if glob:
        res["obs"] = readings(xin, go, iu)
        kh = NS.half_k(go, k)
        _, U = NS.eig_desc(gi)
        _, V = NS.eig_desc(go)
        res["obs"]["global"] = float(((U[:, :kh].T @ V[:, :kh]) ** 2).sum()
                                     / kh)
        res["k_half"] = kh
        res["free_out"] = NS.free_out(pre, post, n, sel)
    del go
    base = {r: [] for r in READINGS + (("global",) if glob else ())}
    moved, left = [], 0
    for b in range(G["B"]):
        rng = np.random.default_rng([SEED, s, j, b])
        p, q2, mv, lf = NS.rewire_outputs(pre, post, n, sel, rng, None,
                                          G["strata"][scheme])
        gi2, go2 = C.grams(p, q2, np.ones(len(p)), n, sel)
        if b == 0:
            #: The rewiring keeps every input: G_in is the observed one.
            assert np.array_equal(gi2, gi), "G_in changed under rewiring"
        del gi2
        for r, v in readings(xin, go2, iu).items():
            base[r].append(v)
        if glob:
            _, V = NS.eig_desc(go2)
            base["global"].append(float(((U[:, :kh].T @ V[:, :kh]) ** 2)
                                        .sum() / kh))
        moved.append(mv)
        left = max(left, lf)
    res.update(base=base, moved=float(np.mean(moved)), left=int(left))
    return res


def mc_p(obs, base):
    """``lib.stats.difference_test`` for one observed value against its
    draws: the two-sided Monte Carlo p."""
    b = np.asarray(base, float)
    c = b.mean()
    k = int((np.abs(b - c) >= abs(obs - c) - 1e-12).sum())
    return float((1 + k) / (len(b) + 1))


def measure(key, workers):
    t0 = time.time()
    pre, post, wt, n, name, allow = JOBS[key]()
    cand = NS.population(name, n, allow)
    S = samples(cand)
    assert len(np.unique(np.concatenate(S))) == N_SAMPLE * NS.SEL
    print(f"{name}: {len(cand):,} cells, {N_SAMPLE} disjoint samples of "
          f"{NS.SEL:,}, B = {B}  (load {time.time() - t0:.0f} s)", flush=True)
    strata = {k: None if k == "any" else C.edge_strata(name, pre, post, k)
              for k in SCHEMES}
    print(f"  strata  {time.time() - t0:.0f} s", flush=True)
    state = dict(pre=pre, post=post, n=n, samples=S, strata=strata, B=B)
    #: The heavy jobs (``any``, with an eigendecomposition per draw) first.
    jobs = [(s, j) for j in range(len(SCHEMES)) for s in range(N_SAMPLE)]
    rows = {}
    with get_context("spawn").Pool(workers, initializer=_init,
                                   initargs=(state,)) as pool:
        for i, r in enumerate(pool.imap_unordered(task, jobs, chunksize=1)):
            rows[(r["s"], r["scheme"])] = r
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)}  {time.time() - t0:.0f} s",
                      flush=True)
    out = {"name": name, "n_usable": int(len(cand)), "n_panel": NS.SEL,
           "n_sample": len(S), "B": B, "alpha": ALPHA,
           "perm_seed": PERM_SEED, "seed": SEED,
           "samples": [{"cells": int(len(S[s])),
                        "k_half": rows[(s, "any")]["k_half"],
                        "free_out": rows[(s, "any")]["free_out"],
                        "observed": rows[(s, "any")]["obs"]}
                       for s in range(N_SAMPLE)],
           "tests": {}}
    for scheme in SCHEMES:
        for r in READINGS + (("global",) if scheme == "any" else ()):
            obs = [rows[(s, "any")]["obs"][r] for s in range(N_SAMPLE)]
            base = [rows[(s, scheme)]["base"][r] for s in range(N_SAMPLE)]
            p = [mc_p(o, b) for o, b in zip(obs, base)]
            q = [float(np.arctanh(o) - np.arctanh(np.mean(b)))
                 for o, b in zip(obs, base)]
            out["tests"][f"{scheme}/{r}"] = {
                "observed": obs, "base_mean": [float(np.mean(b)) for b in base],
                "base_sd": [float(np.std(b, ddof=1)) for b in base],
                "q": q, "p": p,
                "n_pass": int(sum(x < ALPHA for x in p)),
                "baseline": base}
        out.setdefault("moved", {})[scheme] = float(np.mean(
            [rows[(s, scheme)]["moved"] for s in range(N_SAMPLE)]))
        out.setdefault("left", {})[scheme] = int(max(
            rows[(s, scheme)]["left"] for s in range(N_SAMPLE)))
    out["seconds"] = time.time() - t0
    for t, v in out["tests"].items():
        print(f"  {t:24s} pass {v['n_pass']:2d}/{N_SAMPLE}   q "
              f"{np.mean(v['q']):+.3f} ({min(v['q']):+.3f} to "
              f"{max(v['q']):+.3f})   max p {max(v['p']):.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flywire", action="store_true")
    ap.add_argument("--malecns", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for key in ("flywire", "malecns"):
        if not getattr(a, key) or key in out:
            continue
        out[key] = measure(key, a.workers)
        json.dump(out, open(OUT, "w"), indent=1)
        print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
