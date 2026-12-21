"""Collect what Figure 7 shows into ``processed/fig7/fig7.json``.

The connectomes are the same measurement again, on wiring nobody trained.
Panel d needs one derived quantity that no single report holds: the two
readings of alignment placed on the same axes. ``global`` is the eigenspace
overlap, which is blind to the hidden basis; ``local`` is the neuron-wise
correlation, which is not. Panel d plots the overlap ABSOLUTE; the rescaled
form ``(overlap - chance) / (1 - chance)``, which divides out the chance level
``k/N`` each system carries, is computed alongside it and stays in the caption.
For the connectomes ``k`` is the leading directions carrying half of
``trace(G_out)``, and the rewiring is read at that same ``k``.

Reads, and recomputes nothing except the tests, that rescaling and the MLP
arms::

    processed/fig7/null_spread.json                 the second order and global
                                                    readings, 200 samples each
    processed/fig7/mc_disjoint.json                 the flies' per-sample tests
    processed/fig7/fig7_whole.json                  reciprocity and the first
                                                    order, read whole
    processed/fig7/rewired.{json,npz}               panels b and c's pairs

Panel d's network arms are not read from a report at all: they come off the
epoch-20 checkpoint in each run's ``training.pth``, so the backprop and the
DFA arms are measured by one code path at one clock.

    python code/fig7/prepare.py

The flies' second order is tested sample by sample: 25 disjoint samples, each
against 200 rewirings of itself (``simulations/connectome/mc_disjoint.py``,
``lib.stats.per_sample``), stored as ``r2_A_mc``, and panel c's rho_share as
``r2_share_mc``. The subspace overlap is not tested: its differences from the
rewiring are far below a small effect.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from scipy.stats import norm, shapiro, wilcoxon

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]
from lib.stats import difference_test, per_sample                # noqa: E402
ROOT = _ROOT
REPORTS = os.path.join(ROOT, "processed")
OUT = os.path.join(ROOT, "processed", "fig7", "fig7.json")
SEEDS = tuple(range(10))
#: Everything trained in this project is read at epoch 20, the clock Figures 2
#: to 5 use. ``training.pth`` carries a checkpoint per sampled epoch, so this
#: needs no retraining -- only reading the right one.
EPOCH = 20
#: The smallest effect the connectome tests count, as Cohen's q -- the
#: difference of two correlations on the Fisher scale -- and Cohen's threshold
#: for a small one. Below it a difference is negligible however significant.
SESOI_Q = 0.1


def load(name):
    with open(os.path.join(REPORTS, "fig7", name + ".json")) as fh:
        return json.load(fh)


def rescale(overlap, chance):
    """Eigenspace overlap as a fraction of the room above chance."""
    return (overlap - chance) / (1.0 - chance)


def _at_epoch(tag, epoch=EPOCH):
    """The state dict of ``tag`` at ``epoch``, from its training record."""
    rec = torch.load(os.path.join(ROOT, "runs", "mlp", tag, "training.pth"),
                     map_location="cpu", weights_only=False)
    if epoch not in rec["epochs"]:
        raise SystemExit(f"{tag}: no checkpoint at epoch {epoch}")
    return rec["checkpoints"][rec["epochs"].index(epoch)]


def _reading(sd):
    """The two readings of one checkpoint's 128-unit population.

    ``local`` is the neuron-wise correlation in the **quadratic** form -- the
    strict upper triangle of ``G_in = W_pre W_pre^T`` against that of
    ``G_out = W_post^T W_post``, each unordered pair once and the diagonal
    excluded -- which is the form Figures 2, 3, 4 and 6 report. ``global`` is the
    eigenspace overlap rescaled by its own chance level.
    """
    from lib.similarity import alignment_pearson
    from lib.subspace import subspace_metrics

    from lib.alignment import incoming
    # The extended incoming matrix [W | b] (lib.alignment.extended).
    W1, W2 = incoming(sd, 1), sd["layers.2.weight"]
    m = subspace_metrics(W1.numpy(), W2.numpy())
    return (m["overlap"], m["overlap_chance"],
            alignment_pearson(W1, W2, form="quadratic"))


#: Panel d's network arms: Figure 4's three activations under backprop, and
#: ReLU under Figure 3c's DFA (``-eprop-deriv``). Every arm is the same 20-epoch
#: run those figures read, so the networks here are theirs and not retrained.
ACTS = ("identity", "sigmoid", "relu")
TAG = "512_128-{act}-origin-rnd-s{seed}-e20{rule}"


def _arm(act, rule="", epoch=EPOCH):
    rows = [_reading(_at_epoch(TAG.format(act=act, seed=s, rule=rule), epoch))
            for s in SEEDS]
    ov, ch, r = (float(np.mean(x)) for x in zip(*rows))
    return {"overlap": ov, "overlap_chance": ch, "global": rescale(ov, ch),
            "local": r, "epoch": epoch}


def mlp_arms():
    """Both readings for every network arm, straight off the checkpoints.

    The 128-unit population, whose readout is 10-dimensional, so ``k/h`` and
    hence the chance overlap is the same 0.078 for every arm here. The initial
    state is the epoch-0 checkpoint of the same record.
    """
    out = {}
    for act in ACTS:
        out[f"{act}|initial"] = _arm(act, epoch=0)
        out[f"{act}|trained"] = _arm(act)
    out["relu|dfa"] = _arm("relu", "-eprop-deriv")
    return out


def corotation_ceiling(shapes=((128, 512, 10), (128, 512, 128), (128, 512, 3)),
                       n=3, steps=900, lr=0.02, seed=0):
    """Can *any* pair of weight matrices be corotated into local alignment?

    The gauge argument of Figure 4 was made on trained networks, where one
    could still object that training put something there for the rotation to
    find. This asks the question with nothing there at all: two independent
    Gaussian matrices, whose neuron-wise alignment is zero by construction, and
    the same ascent over ``Q = exp(A - A^T)``.

    The answer is that the reachable maximum is set by the *rank* of the
    outgoing Gram and nothing else -- so for a linear network the neuron-wise
    reading carries no information whatever, and the statistic is only
    meaningful where something fixes the basis.
    """
    import torch

    def r_of(A1, A2, Q=None):
        if Q is not None:
            A1, A2 = Q @ A1, Q @ A2
        def up(A):
            #: Quadratic form -- raw inner products, no row normalisation --
            #: because that is the reading the rest of the paper reports, and
            #: a ceiling measured on the cosine form would not bound it.
            G = A @ A.T
            i, j = torch.triu_indices(len(G), len(G), offset=1).unbind()
            return G[i, j]
        a, b = up(A1), up(A2)
        a, b = a - a.mean(), b - b.mean()
        return (a @ b) / (a.norm() * b.norm() + 1e-12)

    g = torch.Generator().manual_seed(seed)
    rows = []
    for h, d_in, d_out in shapes:
        base, best = [], []
        for _ in range(n):
            A1 = torch.randn(h, d_in, generator=g, dtype=torch.float64)
            A2 = torch.randn(h, d_out, generator=g, dtype=torch.float64)
            base.append(r_of(A1, A2).item())
            P = torch.zeros(h, h, dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([P], lr=lr)
            top = -np.inf
            for _ in range(steps):
                r = r_of(A1, A2, torch.matrix_exp(P - P.T))
                opt.zero_grad()
                (-r).backward()
                opt.step()
                top = max(top, r.item())
            best.append(top)
        rows.append({"h": h, "d_in": d_in, "d_out": d_out,
                     "r0": float(np.mean(base)), "r_max": float(np.mean(best))})
    return rows


#: The per-sample tests' summary (``mc_disjoint.py``).
MC = "mc_disjoint"


def per_sample_tests(out):
    """Each fly's second order tested sample by sample, in place: 25
    disjoint samples, each against 200 rewirings of itself."""
    mc = load(MC)
    for c in out["connectome"]:
        if c["key"] in mc:
            c["r2_A_mc"] = per_sample(mc[c["key"]], "any/r2")
            #: Panel c's rho_share, the pairs sharing a partner on both sides.
            c["r2_share_mc"] = per_sample(mc[c["key"]], "any/graded_both")


def main():
    out = {}

    # -- a, the connectomes --------------------------------------------------
    # The complete reconstructions first, MICrONS last: it is the one arm whose
    # arbors could still be truncated, and the panel reads it last. Each
    # species' two sexes are adjacent so they can be read against each other:
    # the worms from one lab's tables, the flies from two pipelines.
    ORDER = [("celegans", "C. elegans"),
             ("celegans_male", "C. elegans male"),
             ("flywire", "FlyWire"),
             ("malecns", "MaleCNS"),
             ("microns", "MICrONS")]
    #: Every reading on 200 samples of cells (the worm and MICrONS read
    #: whole, with 200 baselines), each against its own sample's baseline
    #: (``null_spread.py``).
    ns = load("null_spread")

    def paired_test(obs, base, whole, delta=SESOI_Q):
        """Two-sided MINIMUM-EFFECT test of observed against baseline, and
        the equivalence test that is its complement.

        A test of "no difference at all" is the wrong question here: with 200
        paired samples, or a null that varies only with the shuffle (MICrONS's
        sd is 0.0004), a shift of 0.004 comes out at p < 1e-20. So the null is
        "the effect is NEGLIGIBLE", |q| <= ``delta``, where q is Cohen's effect
        size for two correlations, ``atanh(obs) - atanh(base)``, and ``delta``
        is Cohen's (1988) threshold for a small one. ``p`` rejects it in either
        direction (twice the smaller one-sided p); ``p_eq`` is the TOST that
        the effect lies INSIDE +-delta, so a result can be shown negligible
        rather than merely not shown to matter.

        Sampled (the flies): each of the 200 samples gives an (observed,
        baseline) pair, and both vary from sample to sample, so each one-sided
        test is a Wilcoxon signed-rank test on the paired q, shifted by delta.
        Read whole (the worm, MICrONS): the observed value is fixed and the
        200 baselines are draws from its null, which is normal (Shapiro-Wilk),
        so each one-sided test is a z-test against that normal.
        Returns (p, p_eq, q, z, shapiro p); z is q over its sd, unshifted.
        Kept beside the test the panels mark, ``lib.stats.difference_test``
        (``<key>_p_diff``), with no correction.
        """
        obs, base = np.asarray(obs, float), np.asarray(base, float)
        if whole:
            zb = np.arctanh(base)
            q, s = float(np.arctanh(obs[0]) - zb.mean()), float(zb.std(ddof=1))
            up, lo = norm.sf((q - delta) / s), norm.cdf((q + delta) / s)
            eq = max(norm.sf((q + delta) / s), norm.cdf((q - delta) / s))
            return (float(min(1.0, 2 * min(up, lo))), float(eq), q, q / s,
                    float(shapiro(base).pvalue))
        d = np.arctanh(obs) - np.arctanh(base)
        q = float(d.mean())
        z = float(q / d.std(ddof=1) * np.sqrt(len(d)))
        up = wilcoxon(d - delta, alternative="greater").pvalue
        lo = wilcoxon(d + delta, alternative="less").pvalue
        eq = max(wilcoxon(d + delta, alternative="greater").pvalue,
                 wilcoxon(d - delta, alternative="less").pvalue)
        return float(min(1.0, 2 * min(up, lo))), float(eq), q, z, None

    #: Reciprocity and the first order on every neuron, with no degree
    #: filter, against 200 shuffled graphs and random axonal shuffles
    #: (``prepare_whole.py``): only the second order needs samples, because
    #: its Grams are N x N.
    whole_ = json.load(open(os.path.join(REPORTS, "fig7",
                                         "fig7_whole.json")))["connectome"]

    def spread(v, w):
        """Every reading against its RANDOM baseline, for every connectome
        alike: reciprocity read whole (``w``) against the shuffled graph; the
        first order read whole against the axon shuffled over every cell; the
        second order over the 200 samples of eligible cells (``v``) against
        its own sample's rewired graph -- the naive degree-preserving rewiring;
        the global reading against the same rewired graph. The rewiring keeps
        each sample's inputs and rewires its outputs, so where a sample is
        wired mostly to itself little can move: ``free_out`` is the share of
        its output edges that can. Baselines that also keep the neuropil and
        the predicted transmitter are Supplementary Figure 6's
        (``supp/supp6_baselines_prepare.py``)."""
        out = {"n_sample": v["n_sample"], "whole": v["whole"],
               "n_recip": w["n_recip"], "free_out": v["free_out"]}
        for pre, key, base in (("recip", "reciprocity", "recip_shuf"),
                               ("r1", "first_order", "r1_axon"),
                               ("r2_A", "second_order", "r2_A_null"),
                               ("r2g", "second_order_graded", "r2g_null"),
                               ("g", "global", "g_overlap_rewired")):
            src = w if pre in ("recip", "r1") else v
            t = src[key]
            out.update({
                pre + "_mean": t["mean"], pre + "_sd": t["sd"],
                base + "_mean": t["base_mean"], base + "_sd": t["base_sd"],
                #: Sample 0's own baseline, for the plots that show sample 0.
                base + "_s0": t["baseline"][0],
            })
            if pre == "g":
                #: The subspace overlap is shown, not tested.
                continue
            p_, eq_, q_, z_, sh = paired_test(t["observed"], t["baseline"],
                                              src["whole"])
            #: The test the panels mark (``lib/stats.py``): Monte Carlo
            #: permutation for a reading read whole, paired t over the
            #: samples otherwise; uncorrected. The minimum-effect pair
            #: (``_p``, ``_peq``) is kept beside it.
            st_, pd_, how = difference_test(t["observed"], t["baseline"],
                                            src["whole"])
            out.update({pre + "_p": p_, pre + "_peq": eq_,
                        pre + "_p_diff": pd_, pre + "_stat": st_,
                        pre + "_test": how,
                        pre + "_q": q_, pre + "_z": z_,
                        pre + "_null_shapiro": sh})
        return out

    def row(key, short):
        #: Every reading on ADJACENCY and on the LOG scale -- Pearson on
        #: log(1 + value); for 0/1 entries log(1 + a) is a rescaling, so
        #: reciprocity is the phi coefficient. Panels a and d plot the means
        #: and their sd.
        v = ns[key]
        return {"key": key, "name": short, "n_usable": v["n_usable"],
                "n_panel": v["n_panel"],
                **spread(v, whole_[key])}

    #: No correction for multiple tests: each reading answers its own
    #: question.
    out["connectome"] = [row(k, short) for k, short in ORDER if k in ns]

    # -- b and c, one connectome's Grams on the page, observed and rewired ------
    # FlyWire's whole-brain adjacency Grams and those of its rewired graph, from
    # ``rewired.py``'s data (run code/fig7/rewired.py first):
    # ``null_spread``'s sample 0 and its own rewiring, every pair sharing an
    # input in each graph.
    s8 = json.load(open(os.path.join(REPORTS, "fig7", "rewired.json")))
    s8a = np.load(os.path.join(REPORTS, "fig7", "rewired.npz"))
    key = "flywire"
    np.savez_compressed(
        os.path.join(os.path.dirname(OUT), "fig7_scatter.npz"),
        **{f"{t}_{ax}": s8a[f"{key}_{t}_{ax}"] for t in ("obs", "rew")
           for ax in ("x", "y")})
    out["scatter"] = {"key": key, "n": s8[key]["n"],
                      "obs": s8[key]["obs"], "rew": s8[key]["rew"]}

    # -- d, the two readings on one pair of axes -----------------------------
    out["readings"] = mlp_arms()

    # -- not drawn: what a measurement needs before it means anything --------
    out["corotation"] = corotation_ceiling()

    per_sample_tests(out)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)

    print(f"{'connectome':<20}{'usable':>10}{'recip':>8}{'r1':>8}"
          f"{'r2':>8}{'null':>8}{'global':>8}{'g null':>8}")
    for c in out["connectome"]:
        print(f"{c['name']:<20}{c['n_usable']:>10,}{c['recip_mean']:>+8.3f}"
              f"{c['r1_mean']:>+8.3f}{c['r2_A_mean']:>+8.3f}"
              f"{c['r2_A_null_mean']:>+8.3f}{c['g_mean']:>8.3f}"
              f"{c['g_overlap_rewired_mean']:>8.3f}")
    print("\ncorotation of independent Gaussian matrices:")
    for row in out["corotation"]:
        print(f"  h={row['h']}, d_out={row['d_out']:<4} "
              f"r {row['r0']:+.3f} -> max over Q {row['r_max']:+.3f}")

    print(f"\n{'system':<20}{'global':>9}{'local':>9}")
    for k, v in out["readings"].items():
        print(f"{k:<20}{v['global']:>+9.3f}{v['local']:>+9.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
