"""Supplementary Figure 6's data -- reciprocity, the first order and the second
order against progressively constrained baselines, on the flies, FlyWire at
five synapses and the male CNS at nine.

    python code/supp/supp6_rewired_block_prepare.py   # the second order's
    python code/supp/supp6_baselines_prepare.py       # ~20 min: loads each graph

Each reading climbs a ladder of strata (``lib.connectome.matched_labels``),
place and identity apart, then both:

    any          no label: only the degrees.
    neuropil     the neuropil holding most of a cell's output synapses (as
                 the source of an edge, or the cell whose axon moves) or of
                 its input synapses (as the target).
    transmitter  the cell's predicted transmitter.
    type         the neuropil crossed with the transmitter.

Every label is a cell's, so the readings share one set of strata:

    reciprocity   the whole graph rewired, degree-preserving, within blocks
                  of (source label, target label)
                  (``lib.connectome.edge_strata``; ``any`` one block), so
                  every cell keeps its in- and out-degree and its edges to
                  and from every label.
    first order   Figure 7a's random axonal shuffle (``any``): each cell
                  keeps its in-degree and takes another cell's out-degree;
                  the other cell one of its own stratum
                  (``lib.connectome.matched_strata``) on the rungs above.
    second order  each sample's inputs kept and its outputs rewired within
                  the same blocks (``supp/supp6_rewired_block_prepare.py``), read
                  over every pair (``second_order``) and over the pairs
                  sharing a partner on both sides (``graded``).

How well a majority label describes a cell -- the share of its synapses in
it -- and how much room each stratification leaves -- its strata and blocks,
and the share of axons or edges it moves -- are stored beside the tests
(``labels``).

The first order's ``any`` is Figure 7a's own (``fig7_whole.json``); every
other baseline is drawn here or in ``supp6_rewired_block_prepare.py``, ``N_BASE``
of each. Reciprocity and the first order are read whole, on every neuron; the
second order on ``null_spread``'s 200 samples.
Whether a reading differs from its baseline is ``lib.stats.difference_test``:
the Monte Carlo permutation p for a reading read whole, uncorrected; its size
is Cohen's q. The second order is tested sample by sample: 25 disjoint
samples, each against 200 rewirings of itself on every rung
(``simulations/connectome/mc_disjoint.py``, ``lib.stats.per_sample``),
stored as ``mc`` on each rung. Figure 7a's minimum-effect test and its
equivalence complement are stored beside it, also uncorrected.

Writes ``processed/supp6/supp6.json``.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                   # noqa: E402
import json                                                       # noqa: E402
import sys                                                        # noqa: E402
from multiprocessing import get_context                           # noqa: E402

import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code"),
                os.path.join(_ROOT, "code", "simulations", "connectome")]

from lib import connectome as C                                   # noqa: E402
import null_spread as NS                                          # noqa: E402
from lib.stats import difference_test, paired_test, per_sample   # noqa: E402
from fig7.prepare_whole import strata_summary                     # noqa: E402

ANA = os.path.join(_ROOT, "processed")
OUT = os.path.join(ANA, "supp6", "supp6.json")
N_BASE = 200
SCHEMES = ("any", "neuropil", "transmitter", "type")
#: Its own seeds, apart from every other baseline's.
RECIP_SEED = 5_000_000
JOBS = (("flywire", lambda: C.load_flywire(C.FLY)),
        ("malecns", lambda: C.load_malecns(C.MALECNS)))

G = {}


def _init(state):
    G.update(state)


def recip_task(s):
    out, moved = [], []
    for n_, k in enumerate(SCHEMES):
        rng = np.random.default_rng([RECIP_SEED + s, n_])
        lab, order = G["blocks"][k]
        q, _ = C.block_shuffle(G["pre"], G["post"], lab, rng, order)
        bi, bj = NS.block(G["pre"], q, G["n"], G["sel"])
        out.append(NS.phi_local(bi, bj, len(G["sel"])))
        moved.append(float((q != G["post"]).mean()))
    return s, out, moved


def recip_baselines(pre, post, n, sel, blocks, workers):
    """``N_BASE`` reciprocities on the graph rewired within each scheme's
    blocks of edges, and the share of edges each rewiring moved."""
    state = dict(pre=pre, post=post, n=n, sel=sel, blocks=blocks)
    rows = {}
    with get_context("spawn").Pool(workers, initializer=_init,
                                   initargs=(state,)) as pool:
        for s, res, moved in pool.imap_unordered(recip_task, range(N_BASE)):
            rows[s] = (res, moved)
    return ({key: [rows[s][0][n_] for s in range(N_BASE)]
             for n_, key in enumerate(SCHEMES)},
            {key: float(np.mean([rows[s][1][n_] for s in range(N_BASE)]))
             for n_, key in enumerate(SCHEMES)})


def axon_baselines(indeg, outdeg, strata):
    """``N_BASE`` first orders under each scheme's axonal shuffle, each from
    Figure 7a's axonal seeds."""
    out = {k: [] for k in strata}
    for s in range(N_BASE):
        for k in strata:
            rng = np.random.default_rng(NS.AXON_SEED + s)
            out[k].append(NS.r1_axon(indeg, outdeg, rng, strata[k]))
    return out


def tested(obs, base, whole, extra=None):
    """One rung: the baseline's mean and sd, the effect size q and the
    tests -- the test of a difference (``p_diff``), and Figure 7a's
    minimum-effect and equivalence pair."""
    p, peq, q = paired_test(obs, base, whole)
    stat, pd_, how = difference_test(obs, base, whole)
    return {"base_mean": float(np.mean(base)),
            "base_sd": float(np.std(base, ddof=1)),
            "q": q, "stat": stat, "p_diff": pd_, "test": how,
            "p": p, "peq": peq,
            #: Every draw, for the figure's dots; a reading read whole is
            #: one value.
            "baseline": [float(v) for v in base],
            "observed": [float(v) for v in (obs[:1] if whole else obs)],
            **(extra or {})}


def per_sample_tests(out):
    """The per-sample tests on every rung, in place: the second order over
    every pair (``r2``, panel a) and over the pairs sharing a partner on
    both sides (``graded_both``, panel c's rho_share)."""
    mc = json.load(open(os.path.join(ANA, "fig7", "mc_disjoint.json")))
    for panel, r in (("second_order", "r2"), ("graded", "graded_both")):
        for key, row in out[panel].items():
            for k in SCHEMES:
                row[k]["mc"] = per_sample(mc[key], f"{k}/{r}")


def report(panel, key, row):
    for k in SCHEMES:
        t = row[k]
        print(f"  {panel:<13} {k:<9} obs {row['obs']:+.3f}  base "
              f"{t['base_mean']:+.3f} +- {t['base_sd']:.3f}  q {t['q']:+.3f}"
              f"  {t['test']} {t['stat']:+.1f}  p {t['p_diff']:.2g}",
              flush=True)


def spread(x):
    """Median, quartiles and the shares above one half and four fifths."""
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "q1": float(np.quantile(x, 0.25)),
            "q3": float(np.quantile(x, 0.75)),
            "above_half": float((x > 0.5).mean()),
            "above_0.8": float((x > 0.8).mean())}


def label_stats(name, pre, post, sel, blocks):
    """How well each majority label fits the population's cells, and the
    room each scheme's blocks of edges leave."""
    ni, si = C.cell_neuropils(name, "in")
    no, so = C.cell_neuropils(name, "out")
    nt = C.cell_transmitters(name)
    both = (ni[sel] >= 0) & (no[sel] >= 0)
    out = {"n_neuropils": int(len(C.neuropil_names(name))),
           "input_neuropil_share": spread(si[sel][ni[sel] >= 0]),
           "output_neuropil_share": spread(so[sel][no[sel] >= 0]),
           "input_is_output_neuropil": float((ni[sel] == no[sel])[both].mean()),
           "with_transmitter": float(pd.notna(nt[sel]).mean()),
           "blocks": {}}
    for k, (lab, _) in blocks.items():
        if k == "any":
            continue
        _, size = np.unique(lab, return_counts=True)
        out["blocks"][k] = {"n_blocks": int((size > 1).sum()),
                            "edges_in_shared_blocks":
                                float(size[size > 1].sum() / len(lab))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    whole = json.load(open(os.path.join(ANA, "fig7", "fig7_whole.json")))[
        "connectome"]
    blk = json.load(open(os.path.join(ANA, "supp6",
                                      "supp6_rewired_block.json")))["connectome"]
    out = {"n_base": N_BASE, "schemes": list(SCHEMES), "labels": {},
           "reciprocity": {}, "first_order": {}, "second_order": {},
           "graded": {}}
    for key, load in JOBS:
        pre, post, _, n, name, allow = load()
        print(name, flush=True)
        sel = NS.population(name, n, allow)
        k = len(sel)
        strata = {s: C.matched_strata(name, s)[sel] for s in SCHEMES[1:]}
        summ = {s: strata_summary(v) for s, v in strata.items()}

        #: Reciprocity, read whole on the population's own block, against
        #: the whole graph rewired within blocks of edges.
        w = whole[key]["reciprocity"]
        st = C.null_strata(pre, post, name)
        blocks = {}
        for s in SCHEMES:
            lab = (np.zeros(len(pre), np.int64) if s == "any" else
                   C.edge_strata(name, pre, post, s))
            if st is not None:
                lab = lab * 4 + st
            blocks[s] = (lab, np.argsort(lab, kind="stable"))
        out["labels"][key] = label_stats(name, pre, post, sel, blocks)
        rb, moved = recip_baselines(pre, post, n, sel, blocks, a.workers)
        row = {"obs": w["mean"], "n_cells": int(k)}
        for s in SCHEMES:
            row[s] = tested([w["mean"]] * N_BASE, rb[s], True,
                            {"moved": moved[s]})
        out["reciprocity"][key] = row
        report("reciprocity", key, row)

        #: The first order, read whole.
        indeg = np.bincount(post, minlength=n)[sel]
        outdeg = np.bincount(pre, minlength=n)[sel]
        r1 = NS.r1(indeg, outdeg)
        base = {"any": whole[key]["first_order"]["baseline"],
                **axon_baselines(indeg, outdeg, strata)}
        row = {"obs": r1, "n_cells": int(k)}
        for s in SCHEMES:
            row[s] = tested([r1] * N_BASE, base[s], True,
                            {"strata": summ.get(s)})
        out["first_order"][key] = row
        report("first order", key, row)

        #: The second order, on ``null_spread``'s samples, inputs kept.
        for panel, r in (("second_order", "r2"), ("graded", "graded")):
            src = blk[key][r]
            row = {"obs": src["any"]["mean"], "obs_sd": src["any"]["sd"],
                   "n_cells": blk[key]["n_panel"]}
            for s in SCHEMES:
                t = src[s]
                row[s] = tested(t["observed"], t["baseline"], False,
                                {"moved": t["moved"], "left": t["left"]})
            out[panel][key] = row
            report(panel.replace("_", " "), key, row)
    per_sample_tests(out)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
