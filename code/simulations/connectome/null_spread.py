"""Every connectome reading on many cell samples, each against its own
baseline (Figure 7a and d).

The flies are read on 4,000-cell samples; the worms and MICrONS have fewer
usable cells and are read whole. Samples and baselines are both random, so a
figure that plots them needs their spread, and a claim that a reading clears
its baseline needs a test.

Every reading is taken on each of ``N_SAMPLE`` independent samples S of the
population's neurons -- every neuron, with no degree filter (``population``)
-- and each sample gets its own baseline graph, built on that sample alone:

    reciprocity   phi over the sample's own block A[S, S], off the diagonal.
                  Baseline: the SHUFFLED graph -- the same number of 1s,
                  placed uniformly at random among the k(k - 1) entries.
    first order   each cell's in-degree against its out-degree (whole-graph
                  degrees, Pearson on log(1 + degree)). Baseline: the AXONAL
                  SHUFFLE -- every sample cell keeps its dendrite and takes
                  another sample cell's axon, i.e. its out-degree, so both
                  degree distributions are kept and only their pairing is
                  broken. The shuffled graph over the entries those degrees
                  are read from (every entry in a sample cell's row or column,
                  the same number of 1s placed at random) is kept beside it as
                  ``first_order_graph``. The axonal shuffle within matched
                  cell types and regions is read on whole populations only
                  (``fig7/prepare_whole.py``): a 4,000-cell sample of a fly
                  rarely holds two cells of one type.
    second order  ``G_in = A^T A`` and ``G_out = A A^T`` over S, Pearson on
                  log(1 + G), over every pair (``second_order``) and over the
                  pairs sharing at least one input (``second_order_graded``).
                  Baseline: the REWIRED graph with S's INPUTS KEPT -- every
                  edge into a cell of S stays, so ``G_in`` and the pairs
                  sharing an input are the observed ones, and S's output
                  edges to the rest of the graph (times the export strata for
                  MICrONS) have their targets dealt out again at random among
                  S's cells (``rewire``). Every cell keeps its degrees and the
                  graph stays simple. Edges between two cells of S are inputs
                  too and stay, so where S is wired mostly to itself little
                  can move: the share of S's output edges free to move is
                  stored as ``free_out``.
    global        the eigenspace overlap at the sample's half-mass ``k``, on
                  the observed graph and on the same rewired graph.

A population read whole (the worm, MICrONS) is one sample, so its observed
readings are fixed and its ``N_SAMPLE`` baselines are independent rebuilds.

Each reading is stored with every sample's observed value and baseline
(``test``); the figures test them (``fig7/prepare.py``).

Sample s is ``default_rng(s).choice``.

    python code/simulations/connectome/null_spread.py --celegans \\
        --celegans-male --flywire --malecns --microns

Writes ``processed/fig7/null_spread.json``.
"""

from __future__ import annotations

import os

#: One BLAS thread per worker, set before numpy is imported -- a spawned worker
#: re-imports this module, and eight workers each running a multithreaded
#: eigensolver oversubscribe the machine.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                   # noqa: E402
import json                                                       # noqa: E402
import re                                                         # noqa: E402
import sys                                                        # noqa: E402
import time                                                       # noqa: E402
from multiprocessing import get_context                           # noqa: E402

import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402
import scipy.sparse as sp                                         # noqa: E402
from scipy.stats import pearsonr                                  # noqa: E402

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from lib import connectome as C                                   # noqa: E402
from lib.config import DATA_ROOT, processed_json                   # noqa: E402

OUT = processed_json("fig7", "null_spread")
SEL, HALF = 4000, 0.50
N_SAMPLE = 200
#: The axonal shuffles draw from their own stream, ``default_rng(AXON_SEED +
#: s)``, so adding them left every other baseline's draws where they were.
AXON_SEED = 3_000_000

#: The graph, as each worker holds it. Filled by ``_init`` once per worker:
#: the pool spawns rather than forks, because on macOS neither torch's nor
#: the BLAS eigensolver survives a fork.
G = {}


def population(name, n, allow):
    """The cells every reading is taken on: every neuron, with no degree
    filter, as Lin et al. 2024 read reciprocity. Every node of a fly graph is
    a neuron; the worms' graphs also hold muscles and end organs, so they keep
    the cells of their transmitter table (all neurons); MICrONS, whose export
    reaches only its proofread cells, keeps those (``allow``)."""
    if allow is not None:
        return np.asarray(allow, np.int64)
    if name.startswith("C. elegans"):
        sex = "male" if " male " in name else "herm"
        tab = pd.read_csv(os.path.join(DATA_ROOT, "celegans",
                                       f"{sex}_cells_nt.csv"))
        #: VA01 and VA1 are one cell: the tables disagree on the zero.
        norm = lambda c: re.sub(r"^([A-Z]+)0(\d)$", r"\1\2", str(c))
        cells = {norm(c) for c in tab["Cell"]}
        return np.array([i for i, c in enumerate(C.NODE_IDS[name])
                         if norm(c) in cells], np.int64)
    return np.arange(n)


def _init(state):
    G.update(state)


def logr(A, B, iu):
    """Pearson on log(1 + G) over the strict upper triangle."""
    return float(pearsonr(np.log1p(A[iu]), np.log1p(B[iu])).statistic)


def phi_local(i, j, k):
    """Reciprocity of a 0/1 graph on k nodes given as (i, j) local indices:
    the phi coefficient of A_ij against A_ji over the ordered pairs i != j."""
    B = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(k, k))
    B.sum_duplicates()
    B.setdiag(0)
    B.eliminate_zeros()
    B.data[:] = 1.0
    if B.nnz == 0:
        #: No edge inside the block -- a small sample of a sparse graph --
        #: so there is no connection to be returned: undefined, not 0.
        return float("nan")
    both = B.multiply(B.T).nnz
    dens = B.nnz / (k * (k - 1))
    return float(((both / B.nnz) - dens) / (1.0 - dens))


def block(pre, post, n_nodes, sel):
    """The sample's own block A[S, S] as local (i, j), deduplicated and off
    the diagonal."""
    ri = np.full(n_nodes, -1, np.int64)
    ri[sel] = np.arange(len(sel))
    m = (ri[pre] >= 0) & (ri[post] >= 0)
    i, j = ri[pre[m]], ri[post[m]]
    key = np.unique(i * len(sel) + j)
    i, j = key // len(sel), key % len(sel)
    off = i != j
    return i[off], j[off]


def shuffled_block(m, k, rng):
    """``m`` 1s placed uniformly at random among the k(k - 1) off-diagonal
    entries of a k x k block."""
    idx = rng.choice(k * (k - 1), m, replace=False)
    i, j = idx // (k - 1), idx % (k - 1)
    return i, j + (j >= i)


def shuffled_degrees(m, k, n_nodes, rng):
    """In- and out-degrees of the k sample cells when ``m`` 1s are placed
    uniformly at random among every entry in a sample cell's row or column
    (off the diagonal).

    The region is the k rows of S (n - 1 entries each) and the k columns of S
    over the n - k rows outside S. Local order within a row: the other sample
    cells first, then everything else, so a row entry's column is a sample
    cell exactly when its offset is below k - 1.
    """
    rows = k * (n_nodes - 1)
    idx = rng.choice(rows + (n_nodes - k) * k, m, replace=False)
    out_d = np.zeros(k, np.int64)
    in_d = np.zeros(k, np.int64)
    r = idx[idx < rows]
    s, c = r // (n_nodes - 1), r % (n_nodes - 1)
    np.add.at(out_d, s, 1)
    inner = c < k - 1
    np.add.at(in_d, c[inner] + (c[inner] >= s[inner]), 1)
    np.add.at(in_d, (idx[idx >= rows] - rows) % k, 1)
    return in_d, out_d


def r1(indeg, outdeg):
    return float(pearsonr(np.log1p(indeg), np.log1p(outdeg)).statistic)


def r1_axon(indeg, outdeg, rng, strata=None):
    """The first order after an axonal shuffle: each cell keeps its in-degree
    and takes another cell's out-degree -- any cell's, or with ``strata`` one
    of its own stratum's (``lib.connectome.matched_strata``)."""
    if strata is None:
        return r1(indeg, rng.permutation(outdeg))
    return r1(indeg, C.shuffle_within(outdeg, strata, rng))


def eig_desc(M):
    """``(values, vectors)`` of a symmetrised ``M``, descending -- what
    :func:`lib.alignment.eig_desc` computes, in numpy."""
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    return w[::-1], V[:, ::-1]


def half_k(G_out, k_max):
    ev, _ = eig_desc(G_out)
    pos = ev[ev > 0]
    cum = np.cumsum(pos) / pos.sum()
    return int(min(max(int(np.searchsorted(cum, HALF) + 1), 1), k_max - 1))


def overlap(G_in, G_out, k):
    _, U = eig_desc(G_in)
    _, V = eig_desc(G_out)
    return float(((U[:, :k].T @ V[:, :k]) ** 2).sum() / k)


def blocks(pre, post, n, members, export, edge_strata=None):
    """The edges touching ``members`` and the block of each.

    The block is (source a member?, target a member?) -- times the export
    strata where the graph has them -- so no edge leaves the member set's
    neighbourhood or the export set; with ``edge_strata`` (one per edge,
    :func:`lib.connectome.edge_strata`), crossed with the edge's own.
    Returns the edges and the block of each, for
    :func:`lib.connectome.block_shuffle`.
    """
    inside = np.zeros(n, bool)
    inside[members] = True
    a, b = inside[pre], inside[post]
    touch = a | b
    p, q = pre[touch], post[touch]
    lab = a[touch].astype(np.int64) * 2 + b[touch]
    if export is not None:
        lab = lab * 4 + export[touch]
    if edge_strata is not None:
        lab = lab * (int(edge_strata.max()) + 1) + edge_strata[touch]
    return p, q, lab


def rewire_outputs(pre, post, n, members, rng, export, edge_strata=None):
    """The edges touching ``members`` with their inputs kept and their output
    edges to the rest rewired: within each block (:func:`blocks`, crossed
    with ``edge_strata`` where given) those edges' targets are dealt out
    again at random among their sources, so every degree, and every
    partner's count to and from the members, is kept. Every edge into a
    member stays, from outside or from another member. Returns the edges,
    the new targets, the share of output edges moved and the number the
    repair could not place."""
    p, q, lab = blocks(pre, post, n, members, export, edge_strata)
    inside = np.zeros(n, bool)
    inside[members] = True
    free = inside[p] & ~inside[q]
    q2 = q.copy()
    q2[free], left = C.block_shuffle(p[free], q[free], lab[free], rng)
    return p, q2, float((q2[free] != q[free]).mean()), int(left)


def rewire(pre, post, n, members, rng, export):
    """:func:`rewire_outputs`' graph: the edges touching ``members`` and
    their new targets."""
    p, q2, _, _ = rewire_outputs(pre, post, n, members, rng, export)
    return p, q2


def free_out(pre, post, n, members):
    """The share of the members' output edges that leave the member set:
    the edges :func:`rewire` can move."""
    inside = np.zeros(n, bool)
    inside[members] = True
    a = inside[pre]
    return float((a & ~inside[post]).sum() / max(int(a.sum()), 1))


def graded(Gi, Go, iu):
    """The second order over the pairs sharing at least one input."""
    x, y = Gi[iu], Go[iu]
    share = x > 0
    return float(pearsonr(np.log1p(x[share]), np.log1p(y[share])).statistic)


def task(s):
    """Sample s: every reading on the observed graph and on its baselines."""
    pre, post, n, cand = G["pre"], G["post"], G["n"], G["cand"]
    sel = (cand if G["whole"] else
           np.sort(np.random.default_rng(s).choice(cand, G["N"], replace=False)))
    k = len(sel)
    rng = np.random.default_rng(1_000_000 + s)
    iu = np.triu_indices(k, 1)
    res = {}

    # -- observed -----------------------------------------------------------
    Gi, Go = C.grams(pre, post, np.ones(len(pre)), n, sel)
    res["r2"] = logr(Gi, Go, iu)
    res["r2_graded"] = graded(Gi, Go, iu)
    res["free_out"] = free_out(pre, post, n, sel)
    kh = half_k(Go, k)
    res["k_half"] = kh
    res["g"] = overlap(Gi, Go, kh)
    bi, bj = block(pre, post, n, sel)
    res["recip"] = phi_local(bi, bj, k)
    indeg, outdeg = G["indeg"][sel], G["outdeg"][sel]
    res["r1"] = r1(indeg, outdeg)

    # -- shuffled graph: same number of 1s, placed at random ------------------
    si, sj = shuffled_block(len(bi), k, rng)
    res["recip_shuf"] = phi_local(si, sj, k)
    #: Every 1 in a sample cell's row or column, off the diagonal, counted
    #: once: out-edges of S plus in-edges of S from outside it.
    inside = np.zeros(n, bool)
    inside[sel] = True
    a, b = inside[pre], inside[post]
    m_touch = int(((a | b) & (pre != post)).sum())
    din, dout = shuffled_degrees(m_touch, k, n, rng)
    res["r1_shuf"] = r1(din, dout)

    # -- axonal shuffle: the first order's baseline ---------------------------
    res["r1_axon"] = r1_axon(indeg, outdeg,
                             np.random.default_rng(AXON_SEED + s))

    # -- rewired graph: every degree kept, the inputs too ---------------------
    p2, q2 = rewire(pre, post, n, sel, rng, G["export"])
    Gi2, Go2 = C.grams(p2, q2, np.ones(len(p2)), n, sel)
    res["r2_rew"] = logr(Gi2, Go2, iu)
    res["r2_graded_rew"] = graded(Gi2, Go2, iu)
    res["g_rew"] = overlap(Gi2, Go2, kh)
    return s, res


def test(obs, base):
    """Paired over samples: observed against its own sample's baseline."""
    obs, base = np.asarray(obs, float), np.asarray(base, float)
    sd = float(base.std(ddof=1))
    return {"mean": float(obs.mean()),
            "sd": float(obs.std(ddof=1)) if np.ptp(obs) > 0 else 0.0,
            "base_mean": float(base.mean()), "base_sd": sd,
            "diff_mean": float((obs - base).mean()),
            "diff_sd": float((obs - base).std(ddof=1)),
            "z": float((obs.mean() - base.mean()) / sd) if sd > 0 else None,
            "p_above": float((1 + (base >= obs).sum()) / (1 + len(obs))),
            "p_below": float((1 + (base <= obs).sum()) / (1 + len(obs))),
            "observed": obs.tolist(), "baseline": base.tolist()}


def measure(pre, post, n, name, allow, n_sample, workers):
    t0 = time.time()
    indeg = np.bincount(post, minlength=n)
    outdeg = np.bincount(pre, minlength=n)
    cand = population(name, n, allow)
    N = min(SEL, len(cand))
    whole = N == len(cand)
    st = C.null_strata(pre, post, name)
    state = dict(pre=pre, post=post, n=n, cand=cand, N=N, whole=whole,
                 indeg=indeg, outdeg=outdeg,
                 export=None if st is None else st.astype(np.int64))
    print(f"{name}: {len(cand):,} cells, "
          f"{'read whole' if whole else f'{N:,}-cell samples'}, "
          f"{n_sample} {'baselines' if whole else 'samples'}", flush=True)
    rows = {}
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(state,)) as pool:
        for i, (s, res) in enumerate(
                pool.imap_unordered(task, range(n_sample), chunksize=1)):
            rows[s] = res
            if (i + 1) % max(1, n_sample // 10) == 0:
                print(f"  {i + 1}/{n_sample}  {time.time() - t0:.0f} s",
                      flush=True)
    R = {key: [rows[s][key] for s in range(n_sample)] for key in rows[0]}
    out = {
        "name": name, "n_usable": int(len(cand)), "n_panel": int(N),
        "whole": bool(whole), "n_sample": n_sample,
        "baseline": {"reciprocity": "shuffled graph on the sample block",
                     "first_order": "axonal shuffle over the sample's cells",
                     "first_order_graph": "shuffled graph on the sample's "
                                          "rows and columns",
                     "second_order": "rewired graph, the sample's inputs "
                                     "kept and its outputs rewired",
                     "global": "the same rewired graph"},
        "reciprocity": test(R["recip"], R["recip_shuf"]),
        "first_order": test(R["r1"], R["r1_axon"]),
        "first_order_graph": test(R["r1"], R["r1_shuf"]),
        "second_order": test(R["r2"], R["r2_rew"]),
        "second_order_graded": test(R["r2_graded"], R["r2_graded_rew"]),
        "free_out": float(np.mean(R["free_out"])),
        "seconds": time.time() - t0,
    }
    out["global"] = dict(test(R["g"], R["g_rew"]), k_half=R["k_half"],
                         chance=float(np.mean(R["k_half"])) / N)
    for key, lab in (("reciprocity", "recip "), ("first_order", "first "),
                     ("second_order", "second"),
                     ("second_order_graded", "graded"), ("global", "global")):
        t = out[key]
        print(f"  {lab} {t['mean']:+.4f} +- {t['sd']:.4f}   baseline "
              f"{t['base_mean']:+.4f} +- {t['base_sd']:.4f}   z {t['z'] or float('nan'):+.1f}"
              f"   p {min(t['p_above'], t['p_below']):.4f}", flush=True)
    print(f"  ({out['seconds']:.0f} s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--celegans", action="store_true")
    ap.add_argument("--celegans-male", action="store_true")
    ap.add_argument("--flywire", action="store_true")
    ap.add_argument("--malecns", action="store_true")
    ap.add_argument("--microns", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = []
    if a.celegans:
        jobs.append(("celegans", C.load_celegans))
    if a.celegans_male:
        jobs.append(("celegans_male", lambda: C.load_celegans("male")))
    if a.microns:
        jobs.append(("microns", lambda: C.load_microns(C.MICRONS)))
    if a.flywire:
        jobs.append(("flywire", lambda: C.load_flywire(C.FLY)))
    if a.malecns:
        jobs.append(("malecns", lambda: C.load_malecns(C.MALECNS)))
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for key, load in jobs:
        pre, post, wt, n, name, allow = load()
        out[key] = measure(pre, post, n, name, allow, N_SAMPLE, a.workers)
        json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
