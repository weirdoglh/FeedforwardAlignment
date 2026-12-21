"""Measure everything Figure 2 shows, once, into ``processed/fig2/fig2.json``.

This is the script that reaches furthest outside its own folder: it
reads trained runs from ``runs/`` and an analysis summary from
``processed/``. The figure script then draws from the JSON alone, so the
figure rebuilds in a second and the measurement is a separate, auditable step.

    python code/fig2/prepare.py

The measured layer
------------------
The network has two hidden populations. Everything the figure shows as a
scatter or a matrix comes from **hidden 2**, the 128-unit layer: its incoming
weights are ``layers.1.weight`` and its outgoing weights ``layers.2.weight``.
The trajectories keep both populations, so the choice is visible rather than
hidden. Alignment is stronger in hidden 2 than in hidden 1, second order, and
128 units make a legible matrix.

The two orders
--------------
Figure 1d defined the second-order relations as inner products between identity
vectors. Collect them into two matrices over the ``h`` neurons of the measured
layer,

    G_in[i,j]  = <u_i, u_j>     the divergent relation, for every pair
    G_out[i,j] = <v_i, v_j>     the convergent relation

and the figure's two columns are the two parts of those matrices:

    first order   the diagonal, ||u_i||^2 against ||v_i||^2 -- one number per
                  neuron, no pair involved. Reported as corr(||u_i||, ||v_i||).
    second order  the off-diagonal, <u_i,u_j> against <v_i,v_j> over pairs.

They are not independent: the Gram factors as ``norm (*) cosine``, so a strong
first-order relation inflates the second-order one. That is the reason both are
drawn, side by side, from the same matrices.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from lib import alignment as A
from lib.config import processed_json

ROOT = _ROOT

#: The network, the clock and the seeds Figure 2 is measured on.
#:
#: Twenty epochs: every axis in the figure stops at 20 -- the task is over by
#: epoch 2 and both alignments have turned by about 18 -- so the runs are
#: trained to the clock the figure uses, and ``model_trained.pth`` and the
#: last checkpoint (which ``graded.py`` reads) are the same weights.
#:
#: Ten seeds. Panel b draws every seed faintly under their mean and the spread
#: is the evidence that the trajectory is the network's and not one draw's.
EPOCHS = 20
SEEDS = tuple(range(10))
#: There is no shuffled-label arm in Figure 2. That control is an argument
#: about memorisation -- with the labels destroyed the network can only
#: memorise, so any alignment it still reaches is alignment the task did not
#: supply -- and it needs a network that has actually memorised. At 20 epochs
#: this one reaches 38% train accuracy, so the arm would have cost half the
#: training and supported nothing. Figure 3 is where that control belongs, on
#: runs long enough to earn it; the tag here carries no label condition at all
#: so that a shuffled-label run cannot be addressed from this figure by
#: accident.
TAG = "512_128-relu-origin-rnd-s%%d-e%d" % EPOCHS
RUN = TAG % 0
OUT = os.path.join(ROOT, "processed", "fig2", "fig2.json")
LAYER = 1                  # the measured population: hidden 2, 128 units
N_SCATTER = 4000
BLOCK = 20                 # neurons shown in the matrix sub-block
N_DIGITS = 20              # two per class, in class order: panel a's two columns
STRIP_CELLS, STRIP_IN, STRIP_OUT = 3, 8, 6     # the cartoon cells of panel c


def mnist_digits(n=N_DIGITS):
    """Training images from the project's copy, every class equally often.

    Returned pass by pass and in class order within a pass -- 0 to 9, then 0 to
    9 again -- so a column-major grid of ``n / passes`` rows puts one full run
    of the label set in each column. ``N_DIGITS`` is 20: the panel's two
    columns are the ten classes twice over, which shows the within-class
    variety as well as the label set, and lets the words "10 classes" beside
    them be the picture rather than a claim about it.
    """
    from torchvision import datasets
    ds = datasets.MNIST(os.path.join(ROOT, "data"), train=True, download=False)
    per = -(-n // 10)
    by_class = {c: [] for c in range(10)}
    for img, lab in zip(ds.data.numpy(), ds.targets.numpy()):
        c = int(lab)
        if len(by_class[c]) < per:
            by_class[c].append(img)
        if all(len(v) == per for v in by_class.values()):
            break
    imgs = [{"label": c, "px": by_class[c][k].astype(int).tolist()}
            for k in range(per) for c in range(10)]
    return imgs[:n]


# ------------------------------------------------------------------ measures
# Every formula below lives in :mod:`lib.alignment`. The wrappers here convert
# to numpy and to plain floats, which is what the rest of this script and the
# JSON want. Nothing is reimplemented: if a definition changes, it changes in
# one place.
def grams(W_pre, W_post):
    """``G_in`` from the rows of ``W_pre``, ``G_out`` from the columns of ``W_post``."""
    G_in, G_out = A.grams(W_pre, W_post)
    return G_in.numpy(), G_out.numpy()


def norms(W_pre, W_post):
    """The first-order pair: how much each neuron receives, and how much it sends."""
    a, b = A.norms(W_pre, W_post)
    return a.numpy(), b.numpy()


def upper(M):
    return A.offdiag(M).numpy()


def pcor(X, Y):
    return float(A.pair(X, Y))


def first_order_r(W_pre, W_post):
    return A.first_order_r(W_pre, W_post)


def random_orthonormal(h, rng):
    """Haar on the full orthonormal group ``O(h)``, both components."""
    return A.random_orthonormal(h, rng)


# ------------------------------------------------------------------ the run
def state_dict(tag, which):
    sd = torch.load(os.path.join(ROOT, "runs", "mlp", tag, f"model_{which}.pth"),
                    map_location="cpu", weights_only=False)
    return sd.get("state_dict", sd) if isinstance(sd, dict) else sd


def as_weights(sd):
    return [sd[f"layers.{i}.weight"].detach().numpy().astype(np.float64)
            for i in range(3)]


def weights(tag, which):
    return as_weights(state_dict(tag, which))


def as_incoming(sd):
    """Each layer's *extended* incoming matrix ``[W | b]``: neuron ``i``'s
    incoming vector with its bias appended as the weight from a constant input
    (``lib.alignment.extended``). Every reading of a hidden population takes
    its incoming side from here and its outgoing side from :func:`as_weights`;
    the forward pass keeps ``W`` and ``b`` apart."""
    return [np.concatenate([sd[f"layers.{i}.weight"].detach().numpy(),
                            sd[f"layers.{i}.bias"].detach().numpy()[:, None]],
                           axis=1).astype(np.float64)
            for i in range(3)]


def layer_pair(sd, layer):
    """``(W~_pre, W_post)`` of hidden population ``layer``: the extended
    incoming matrix and the outgoing one."""
    return as_incoming(sd)[layer], as_weights(sd)[layer + 1]


def scatter(W_pre, W_post, rng):
    """``G_in`` against ``G_out`` over pairs, subsampled for drawing.

    The Gram form, not the cosine one: these are the inner products Fig. 1d
    defines.
    """
    x, y = (upper(M) for M in grams(W_pre, W_post))
    r = float(np.corrcoef(x, y)[0, 1])
    idx = (rng.choice(x.size, N_SCATTER, replace=False)
           if x.size > N_SCATTER else np.arange(x.size))
    lim = [float(np.quantile(v, q)) for v in (x, y) for q in (0.005, 0.995)]
    return {"x": x[idx].round(5).tolist(), "y": y[idx].round(5).tolist(),
            "r": r, "n_pairs": int(x.size), "lim": lim}


def scatter_first(W_pre, W_post):
    """``||u_i||`` against ``||v_i||``, one point per neuron -- all of them."""
    a, b = norms(W_pre, W_post)
    return {"x": a.round(5).tolist(), "y": b.round(5).tolist(),
            "r": float(np.corrcoef(a, b)[0, 1]), "n": int(a.size)}


def stars(p):
    """The usual asterisks, and n.s. when the null cannot be rejected."""
    return "***" if p < 0.001 else "**" if p < 0.01 else (
        "*" if p < 0.05 else "n.s.")


def shuffle_tests(W_pre, W_post, n=1000, seed=7):
    """What has to stay intact for the alignment to survive.

    ``identity``  relabel the neurons -- the same permutation applied to both
                  sides. Nothing about the network changed, only the order we
                  wrote the units down in, so the alignment must not move.
    ``sides``     permute one side only, so each cell keeps its dendrite but
                  inherits another cell's axon. Breaks the pairing that makes a
                  neuron an identity, while leaving both matrices intact.
    ``synapse``   shuffle the individual outgoing weights, destroying the
                  structure of every output vector rather than just its owner.
    """
    true = pcor(*grams(W_pre, W_post))
    rng = np.random.default_rng(seed)
    h = W_pre.shape[0]
    out = {}
    for name in ("identity", "sides", "synapse"):
        vals = []
        for _ in range(n):
            #: Not ``A, B``: ``A`` is this module's name for ``lib.alignment``,
            #: and binding it locally makes the import unreachable for the
            #: whole function.
            if name == "identity":
                p = rng.permutation(h)
                pre_s, post_s = W_pre[p], W_post[:, p]
            elif name == "sides":
                pre_s, post_s = W_pre, W_post[:, rng.permutation(h)]
            else:
                flat = W_post.ravel().copy()
                rng.shuffle(flat)
                pre_s, post_s = W_pre, flat.reshape(W_post.shape)
            vals.append(pcor(*grams(pre_s, post_s)))
        vals = np.asarray(vals)
        sd = float(vals.std(ddof=1))
        # One-sided permutation p, with the observed value counted in the null
        # as it must be. With n draws the smallest attainable value is
        # 1/(n+1), so n has to be at least 1000 for *** to be honest.
        p = float((1 + np.sum(vals >= true)) / (n + 1))
        out[name] = {"true": true, "mean": float(vals.mean()), "std": sd,
                     "z": float((true - vals.mean()) / sd) if sd > 1e-12 else None,
                     "max_abs_dev": float(np.max(np.abs(vals - true))),
                     "p": p, "stars": stars(p), "p_floor": 1.0 / (n + 1),
                     "samples": vals.round(5).tolist(), "n": int(n)}
    return out


def strips(W_pre, W_post, seed=5):
    """A few real weight vectors, for the cartoon cells that illustrate the shuffles.

    Three well-used neurons, a handful of their incoming entries and a handful
    of their outgoing ones. Drawn as small patches, so a cell is a *pair* of
    patterns and a shuffle is visibly something done to that pairing.
    """
    rng = np.random.default_rng(seed)
    a, b = norms(W_pre, W_post)
    cells = np.argsort(a * b)[-STRIP_CELLS:][::-1]
    cols = np.sort(rng.choice(W_pre.shape[1], STRIP_IN, replace=False))
    rows = np.sort(rng.choice(W_post.shape[0], STRIP_OUT, replace=False))
    return {"u": np.abs(W_pre[np.ix_(cells, cols)]).round(5).tolist(),
            "v": np.abs(W_post[np.ix_(rows, cells)].T).round(5).tolist(),
            "cells": cells.tolist()}


def accuracy():
    """Train and test accuracy per epoch, mean over the seeds, true labels.

    Drawn above the alignment trajectory so the two time courses can be read
    against each other: the question is whether alignment appears while the
    network is still learning or only after it has stopped.
    """
    tr, te, ep = [], [], None
    for s in SEEDS:
        t = torch.load(os.path.join(ROOT, "runs", "mlp", TAG % s,
                                    "training.pth"),
                       map_location="cpu", weights_only=False)
        tr.append(list(t["train_acc"]))
        te.append(list(t["test_acc"]))
        n = len(t["train_acc"])
        if ep is None:
            ep = list(range(n))
        elif n != len(ep):
            raise ValueError(f"{TAG % s} has a different epoch count")
    return {"epochs": ep,
            "train": np.round(np.mean(tr, axis=0), 3).tolist(),
            "test": np.round(np.mean(te, axis=0), 3).tolist(),
            "test_sd": np.round(np.std(te, axis=0, ddof=1), 3).tolist()}


def first_order_trajectories():
    """corr(||u_i||, ||v_i||) at every checkpoint, both populations, every seed.

    The controls report already carries the second-order trajectory; the
    first-order one is one line of arithmetic per checkpoint, so it is cheaper
    to recompute here than to re-run the analysis.
    """
    epochs, rows = None, {0: [], 1: []}
    for s in SEEDS:
        t = torch.load(os.path.join(ROOT, "runs", "mlp", TAG % s,
                                    "training.pth"),
                       map_location="cpu", weights_only=False)
        if epochs is None:
            epochs = list(t["epochs"])
        elif list(t["epochs"]) != epochs:
            raise ValueError(f"{TAG % s} has different checkpoints")
        per = {0: [], 1: []}
        for sd in t["checkpoints"]:
            for p in (0, 1):
                per[p].append(first_order_r(*layer_pair(sd, p)))
        for p in (0, 1):
            rows[p].append(per[p])
    out = {str(p): np.round(rows[p], 5).tolist() for p in (0, 1)}
    return out, epochs


def main():
    rng = np.random.default_rng(0)
    out = {"run": RUN, "layer": LAYER}

    W1 = weights(RUN, "trained")
    pre0, post0 = layer_pair(state_dict(RUN, "initial"), LAYER)
    pre1, post1 = layer_pair(state_dict(RUN, "trained"), LAYER)
    h = pre1.shape[0]
    out["h"] = h
    out["shape"] = [W1[0].shape[1]] + [w.shape[0] for w in W1]

    # Both orders, before and after, on the measured layer.
    out["scatter_init"] = scatter(pre0, post0, rng)
    out["scatter_trained"] = scatter(pre1, post1, rng)
    out["first_init"] = scatter_first(pre0, post0)
    out["first_trained"] = scatter_first(pre1, post1)

    G_in, G_out = grams(pre1, post1)
    out["shuffle_tests"] = shuffle_tests(pre1, post1)
    out["strips"] = strips(pre1, post1)

    # A legible sub-block of the two matrices. Order it by the leading
    # eigenvector of G_in, so neurons that receive alike sit next to each
    # other. Whether G_out then shows the same blocks is the whole question,
    # so the ordering must come from one side only -- never from both.
    a, b = norms(pre1, post1)
    pick = np.argsort(a * b)[-int(2.5 * BLOCK):][::2][:BLOCK]
    sub = G_in[np.ix_(pick, pick)]
    vals, vecs = np.linalg.eigh(0.5 * (sub + sub.T))
    pick = pick[np.argsort(vecs[:, int(np.argmax(vals))])]
    out["block"] = {
        "G_in": G_in[np.ix_(pick, pick)].round(4).tolist(),
        "G_out": G_out[np.ix_(pick, pick)].round(4).tolist(),
        "n": int(BLOCK)}

    out["digits"] = mnist_digits()

    ctl = json.load(open(processed_json("fig2", "alignment_controls")))
    out["epochs"] = ctl["epochs"]
    out["population_names"] = ctl["population_names"]
    out["trajectories"] = {pop: ctl["trajectories"]["origin"][pop]["combined"]
                           for pop in ("0", "1")}
    out["n_seeds"] = len(ctl["seeds"])

    first, epochs = first_order_trajectories()
    if epochs != out["epochs"]:
        raise ValueError("checkpoint epochs disagree with the controls report")
    out["trajectories_first"] = first
    out["accuracy"] = accuracy()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)

    name = out["population_names"][LAYER]
    print(f"run {RUN}   measured: {name}   h={h}")
    print(f"  2nd order r: init {out['scatter_init']['r']:+.4f}"
          f"   trained {out['scatter_trained']['r']:+.4f}"
          f"   ({out['scatter_trained']['n_pairs']} pairs)")
    print(f"  1st order r: init {out['first_init']['r']:+.4f}"
          f"   trained {out['first_trained']['r']:+.4f}")
    for nm, v in out["shuffle_tests"].items():
        z = "exact" if v["z"] is None else f"z {v['z']:6.1f}"
        print(f"  shuffle {nm:<9} true {v['true']:+.4f}  shuffled "
              f"{v['mean']:+.4f} +/- {v['std']:.4f}  {z}"
              f"  p {v['p']:.4f} {v['stars']:<4}"
              f"  max dev {v['max_abs_dev']:.1e}")
    for pop in ("0", "1"):
        f = np.array(out["trajectories_first"][pop])[:, -1]
        q = np.array(out["trajectories"][pop])[:, -1]
        print(f"  pop {pop}  epoch {EPOCHS}:  r1 {f.mean():+.3f}"
              f" +/- {f.std(ddof=1):.3f}   r2 {q.mean():+.3f}"
              f" +/- {q.std(ddof=1):.3f}   ({len(SEEDS)} seeds)")
    acc = out["accuracy"]
    print(f"  accuracy: train {acc['train'][-1]:.1f}%  test {acc['test'][-1]:.2f}%"
          f"  (test passes 95% at epoch "
          f"{next(i for i, v in enumerate(acc['test']) if v >= 95)})")
    print(f"  digits: {[d['label'] for d in out['digits']]}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
