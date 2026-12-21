"""What Figure 2 measures at epoch 20, into ``processed/fig2/fig2.json``.

    python code/fig2/graded.py

The runs are trained to **epoch 20**, which is where every axis in the figure
stops -- the task is over by epoch 2 and both alignments have turned by about
18. ``EPOCH`` and the end of training are therefore the same moment:
``model_trained.pth``, ``training.pth``'s last checkpoint and ``EPOCH`` all
name the same weights. It patches these keys and nothing else:

``graded``           panel c's manipulation curves.
``first_trained``    panel b's two right-hand scatters, and
``scatter_trained``  the clouds themselves, not just the ``r`` over them,
``trained_epoch``    and the checkpoint they were read on.

The scatters are recomputed here from the same checkpoint as the curves, so
b's second-order scatter and c's intact value agree by construction.

Each manipulation is applied to a growing fraction ``f`` of the measured
layer's 128 neurons, and both the second-order correlation and the network's
test accuracy are read off at every step: a *curve* says how the relation
goes, and how it goes is the finding.

The five manipulations
----------------------
Every one of them touches only the measured layer, hidden 2, whose incoming
weights are ``layers.1.weight`` and outgoing ``layers.2.weight``. ``m =
round(f h)`` neurons are drawn at random and

``identity``  are relabelled: one permutation of those m, applied to the
              incoming *and* outgoing side. Nothing about the network changed,
              only the order the units are written down in, so both curves must
              be flat -- this is the control, and its zero spread is what says
              the machinery is right.
``sides``     keep their dendrites but inherit each other's axons: the same
              permutation on the outgoing side only. The pairing that makes a
              neuron an identity is broken while both matrices stay intact.
``synapse``   is not graded by picking cells either, for the same reason the
              rotation is not: confining the shuffle to the 10 x m block of m
              chosen cells leaves the other 128 - m axons entry-for-entry
              intact, so at f = 0.5 half of them were never touched. It is
              graded over the **whole** 10 x 128 outgoing matrix instead --
              round(f * 1280) synapses drawn from anywhere in it, their values
              permuted among themselves -- which at f = 0.5 reaches 127 of the
              128 axons. That is what a fraction of the synapses means.
``prune``     draws the same synapses as ``synapse`` -- round(f * 1280) from
              anywhere in the outgoing matrix -- and **deletes** them instead
              of permuting them. It is the control that separates the two
              things a manipulation can do to a synapse: move it to another
              axon, or take it away.

              It was added expecting a separation, and there is almost none.
              The argument for expecting one is real but turns out to be the
              small term: zeroing each entry independently with probability p
              multiplies every off-diagonal entry of
              ``G_out = W_post^T W_post`` by ``(1 - p)^2`` in expectation, and
              a correlation cannot see a common scale factor, so the
              systematic part of pruning is invisible to ``r``. What is left
              is the variance, and here that dominates: ``G_out(i,j)`` is a
              sum over only ``d_out = 10`` terms, so deleting a fraction of
              them is a large relative perturbation of every entry. Measured,
              pruning lands on the permutations' own curve to within 0.01 in
              ``r`` out to a relative damage of about 0.7 and only then falls
              below it, on its way to an outgoing matrix that is identically
              zero. That is the panel's claim tested against a manipulation of
              a different kind, and it survives.
``rotation``  is the one that is *not* graded by picking neurons, because a
              rotation confined to m coordinates is not a rotation of the
              layer -- it would leave the other 128 - m axons exactly as they
              were. It is graded along the rotation instead: ``Q(f) = Q_1^f``,
              the shortest path in SO(h) from the identity to one Haar-random
              ``Q_1``, applied as ``W_post -> W_post Q(f)^T`` with the incoming
              side untouched. Every ``v_i`` is a mixture of *all* of them at
              every f > 0, over the whole outgoing matrix, and f = 1 is the
              full random rotation. So f means how far the rotation has gone,
              not how much of the layer it reached.

Cost
----
1350 evaluations of a 10,000-image test set, in about a second, because the
input to the measured layer is computed once. Writing the layer's
pre-activation as ``z = a1 W_pre^T + b1``, the manipulations act on it as
cheap right-multiplications: nothing done to the outgoing side touches ``z``
at all, so the three axon manipulations reuse it as it stands, and relabelling
is a permutation of its columns.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

# Same bootstrap every script in ``code/`` carries, and it has to come before
# the first project import: run as ``python code/fig2/graded.py`` the only
# directory on the path is this one, so ``fig2.prepare`` is not importable
# until ``code`` is added.
_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from fig2.prepare import (LAYER, OUT, ROOT, RUN, as_weights, grams, pcor,
                          random_orthonormal, scatter, scatter_first)

#: How much of the layer is touched. Denser near zero, where the curves bend.
FRACTIONS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0)
DRAWS = 30
EPOCH = 20                 # the same clock as panels b and c
SEED = 11
NAMES = ("identity", "sides", "synapse", "prune", "rotation")


def checkpoint(epoch=EPOCH, run=RUN):
    """The state dict saved at ``epoch``, and the test accuracy recorded there."""
    t = torch.load(os.path.join(ROOT, "runs", "mlp", run, "training.pth"),
                   map_location="cpu", weights_only=False)
    i = list(t["epochs"]).index(epoch)
    sd = t["checkpoints"][i]
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    return sd, float(t["test_acc"][epoch])


def test_set():
    """The 10,000 MNIST test images, flattened, exactly as training saw them."""
    from torchvision import datasets
    ds = datasets.MNIST(os.path.join(ROOT, "data"), train=False, download=False)
    x = ds.data.numpy().reshape(len(ds), -1).astype(np.float64) / 255.0
    return x, ds.targets.numpy().astype(int)


def _biases(sd):
    return [sd[f"layers.{i}.bias"].detach().numpy().astype(np.float64)
            for i in range(3)]


def _ext(W_pre, b_pre):
    """The extended incoming matrix ``[W | b]`` that every reading is taken
    on (``lib.alignment.extended``); the forward pass keeps ``W`` and ``b``
    apart."""
    return np.concatenate([W_pre, b_pre[:, None]], axis=1)


def _accuracy(z, W_post, b_post, y, tail=()):
    """Test accuracy from the measured layer's pre-activation onwards.

    ``tail`` is the ``(W, b)`` of every layer after ``W_post``: empty for
    hidden 2, whose outgoing matrix is the readout, and the readout itself for
    hidden 1, whose outgoing matrix feeds hidden 2.
    """
    a = np.maximum(z, 0.0) @ W_post.T + b_post
    for W_t, b_t in tail:
        a = np.maximum(a, 0.0) @ W_t.T + b_t
    return 100.0 * float(np.mean(np.argmax(a, axis=1) == y))


def rotation_path(h, f, rng):
    """``Q_1^f``: the rotation f of the way from the identity to a random one.

    A matrix power by the principal branch, which for a real rotation is the
    geodesic of SO(h) -- eigendecompose ``Q_1``, raise its eigenvalues to f,
    come back. The determinant is forced to +1 first, because an orthogonal
    matrix with determinant -1 has a real eigenvalue at -1 whose fractional
    power is imaginary, and it is not a rotation of anything.

    The point of doing it this way rather than rotating a coordinate subspace
    is that ``Q(f)`` mixes every axon at every f > 0. It acts on the whole
    outgoing matrix, which is what makes it a rotation of the layer at all.
    """
    Q1 = random_orthonormal(h, rng)
    if np.linalg.det(Q1) < 0:
        Q1[:, 0] *= -1.0
    w, V = np.linalg.eig(Q1)
    Q = V @ np.diag(w ** f) @ np.linalg.inv(V)
    if np.abs(Q.imag).max() > 1e-8:
        raise ValueError("Q_1^f came back complex")
    return np.ascontiguousarray(Q.real)


def _subset(h, f, rng):
    m = int(round(f * h))
    return rng.choice(h, m, replace=False) if m else np.empty(0, dtype=int)


def graded(fractions=FRACTIONS, draws=DRAWS, epoch=EPOCH, seed=SEED,
           verbose=False, layer=LAYER):
    """The manipulation curves, on hidden population ``layer`` -- hidden 2 for
    Figure 2, hidden 1 for Supplementary Figure 1."""
    sd, acc_rec = checkpoint(epoch)
    W = as_weights(sd)
    b = _biases(sd)
    pre, post = W[layer], W[layer + 1]
    b_pre, b_post = b[layer], b[layer + 1]
    tail = list(zip(W[layer + 2:], b[layer + 2:]))
    h = pre.shape[0]

    x, y = test_set()
    a_in = x                                    # the measured layer's input
    for W_l, b_l in zip(W[:layer], b[:layer]):
        a_in = np.maximum(a_in @ W_l.T + b_l, 0.0)
    z = a_in @ pre.T + b_pre                    # once, for every manipulation

    E = _ext(pre, b_pre)                        # what the readings see
    r0 = pcor(*grams(E, post))
    acc0 = _accuracy(z, post, b_post, y, tail)
    if abs(acc0 - acc_rec) > 0.05:
        raise ValueError(f"forward pass gives {acc0:.2f}%, the run recorded "
                         f"{acc_rec:.2f}% at epoch {epoch}")

    # ``dmg`` is ||W_out(new) - W_out|| / ||W_out||, recorded because the four
    # manipulations' strengths are *not* commensurate: at f = 0.05 a permutation
    # of 5% of the axons has already moved a quarter of the matrix's norm while
    # a rotation 5% of the way has moved a tenth of it. Any claim that one is
    # gentler than another has to be read at matched damage, not matched f.
    out = {"f": list(fractions), "n": draws, "epoch": epoch, "seed": seed,
           "layer": layer,
           "intact": {"r": r0, "acc": acc0},
           "r": {k: {"mean": [], "sd": []} for k in NAMES},
           "acc": {k: {"mean": [], "sd": []} for k in NAMES},
           "dmg": {k: {"mean": [], "sd": []} for k in NAMES}}
    rng = np.random.default_rng(seed)
    for f in fractions:
        vals = {k: {"r": [], "acc": [], "dmg": []} for k in NAMES}
        for _ in range(draws):
            idx = _subset(h, f, rng)
            perm = rng.permutation(idx)
            for name in NAMES:
                A, B, zz = E, post, z
                if name == "identity":
                    A = E.copy(); A[idx] = E[perm]
                    B = post.copy(); B[:, idx] = post[:, perm]
                    zz = z.copy(); zz[:, idx] = z[:, perm]
                elif name == "sides":
                    B = post.copy(); B[:, idx] = post[:, perm]
                elif name in ("synapse", "prune"):
                    flat = post.ravel().copy()
                    pick = rng.choice(flat.size,
                                      int(round(f * flat.size)), replace=False)
                    flat[pick] = (0.0 if name == "prune"
                                  else rng.permutation(flat[pick]))
                    B = flat.reshape(post.shape)
                else:
                    B = (post if f == 0.0
                         else post @ rotation_path(h, f, rng).T)
                #: At f = 1 the pruned outgoing matrix is identically zero,
                #: so G_out is zero and its upper triangle is constant; with
                #: the epsilon in ``lib.alignment``'s correlation it comes out
                #: as 0. A non-finite reading would be recorded as NaN.
                rr = pcor(*grams(A, B))
                vals[name]["r"].append(rr if np.isfinite(rr) else np.nan)
                vals[name]["acc"].append(_accuracy(zz, B, b_post, y, tail))
                vals[name]["dmg"].append(
                    float(np.linalg.norm(B - post) / np.linalg.norm(post)))
        for name in NAMES:
            for key in ("r", "acc", "dmg"):
                v = np.asarray(vals[name][key], dtype=float)
                out[key][name]["mean"].append(float(np.nanmean(v))
                                              if np.isfinite(v).any()
                                              else float("nan"))
                out[key][name]["sd"].append(
                    float(np.nanstd(v, ddof=1))
                    if np.isfinite(v).sum() > 1 else 0.0)
        if verbose:
            print("  f = %4.2f  " % f + "  ".join(
                "%s %+.3f/%5.1f" % (n[:4], out["r"][n]["mean"][-1],
                                    out["acc"][n]["mean"][-1])
                for n in NAMES))
    return out


def at_epoch(epoch=EPOCH):
    """Panel b's trained scatters, on the ``epoch`` checkpoint."""
    sd, _ = checkpoint(epoch)
    W = as_weights(sd)
    b = _biases(sd)
    pre, post = W[LAYER], W[LAYER + 1]
    E = _ext(pre, b[LAYER])                     # what the readings see
    return {"epoch": epoch,
            "scatter_trained": scatter(E, post, np.random.default_rng(0)),
            "first_trained": scatter_first(E, post)}


def main():
    g = graded(verbose=True)
    e = at_epoch()
    d = json.load(open(OUT))
    d["graded"] = g
    for key in ("scatter_trained", "first_trained"):
        d[key] = e[key]
    d["trained_epoch"] = e["epoch"]
    with open(OUT, "w") as fh:
        json.dump(d, fh)
    print("intact  r %+.3f   accuracy %.2f%%" % (g["intact"]["r"],
                                                 g["intact"]["acc"]))
    for n in NAMES:
        print("  %-9s r %+.3f +/- %.3f   accuracy %5.1f +/- %.1f"
              % (n, g["r"][n]["mean"][-1], g["r"][n]["sd"][-1],
                 g["acc"][n]["mean"][-1], g["acc"][n]["sd"][-1]))
    print(f"patched graded, scatter_trained, first_trained in {OUT}")


if __name__ == "__main__":
    main()
