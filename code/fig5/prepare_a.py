"""Figure 5a -- does the alignment follow the dimension that reads the layer?

The dimensional claim: a layer's neuron-wise alignment tracks how much of its
incoming structure falls inside the subspace the *next* layer can see. The
quantity is ``seen`` below -- the share of ``W_pre``'s squared Frobenius mass
inside the row space of ``W_post`` -- and the number that sets
it at initialisation is ``k/(k+h-1)``, the diagonal's share of ``G_out``'s
squared norm, where ``k`` is the width of whatever reads the layer and ``h``
the layer's own width.

A shape sweep tests it, because it moves the two hidden layers' readout
dimensions in opposite directions at once::

    layer 0 (784 -> h1 -> h2)   read by h2.  k = h2 runs 16 .. 2048
    layer 1 (h1  -> h2  -> 10)  read by the classifier, k = 10 always, while
                                its own width h = h2 runs 16 .. 2048

A sweep of the *input* side (h2 fixed at 128, h1 moving) is the control that
separates "the readout is wider" from "the layer is bigger": it pins layer 1's
own width AND its readout width, so ``seen`` is the only thing left moving for
that series.

What came out (3 seeds, epoch 20, ReLU; the panel reads 5 seeds, and the
script's own printout has the current numbers):

    rank        ``seen`` orders rho *within* every one of the four series,
                r_s = +0.74 .. +1.00, and the saturation is exact -- ``seen``
                reads 1.000, not 0.99, wherever k >= h.
    gain        the four series respond with gains an order of magnitude
                apart, ~0.06 of rho per unit ``seen`` for layer 0 of the
                readout sweep against ~1.0 for layer 1 of the input sweep.
                Layer 0's ``seen`` crosses the entire axis, 0.234 -> 1.000,
                while its rho moves 0.046. Everything large happens on the
                layer read by ten units.
    pooled      over all 24 layer-and-shape combinations rho vs ``seen`` is
                Pearson +0.11. There is no cross-series law, and a pooled
                scatter would be the wrong figure.

``PR_conn/h`` is kept in the output for comparison. It tracks ``seen``
wherever both are free to move, so most of the sweep cannot tell them apart; on the pinned series it has a spread of 0.013
against seed scatter of 0.0002-0.0044 while ``seen`` moves 0.17.

    python code/simulations/mlp/train_grid.py --grid fig5a_size --epochs 20 \
        --save-every 20 --seeds 0 1 2 3 4
    python code/simulations/mlp/train_grid.py --grid fig5a_density --epochs 20 \
        --save-every 20 --seeds 0 1 2 3 4
    python code/fig5/prepare_a.py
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

OUT = os.path.join(_ROOT, "processed", "fig5", "fig5a.json")
SHAPE = [(512, h2) for h2 in (16, 32, 64, 128, 256, 512, 1024, 2048)]
INPUT = [(h1, 128) for h1 in (64, 128, 256, 512, 1024)]
SEEDS = (0, 1, 2, 3, 4)
EPOCH = 20
#: Synapses per unit of the *measured* layer, out of the 512 the first hidden
#: layer offers: a mask drawn once at initialisation and re-imposed on
#: ``layers.1.weight`` after every optimiser step, so the layer stays 128 units
#: wide and only the density of what reaches it changes. This is ``W_pre`` of
#: the alignment itself, not a manipulation two layers upstream, and what is
#: read is the end of training at that density rather than a post-hoc
#: thinning. 512 is dense and is the default run every other grid trains.
DEGREES = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
DENSE = 512


def tag(hidden, seed, K=DENSE):
    t = f"{hidden[0]}_{hidden[1]}-relu-origin-rnd-s{seed}-e{EPOCH}"
    return t if K == DENSE else f"{t}-k{K}l1"


def _run(t, grid="fig5a_size"):
    path = os.path.join(_ROOT, "runs", "mlp", t, "training.pth")
    if not os.path.exists(path):
        sys.exit(f"missing run {t}\n  python code/simulations/mlp/train_grid.py "
                 f"--grid {grid} --epochs {EPOCH} --save-every {EPOCH} "
                 f"--seeds {' '.join(str(s) for s in SEEDS)}")
    return torch.load(path, weights_only=False)


def reading(ck, pop):
    """Everything the dimensional claim is made of, for one layer."""
    W_post = ck[f"layers.{pop + 1}.weight"].double().numpy()
    h, d = ck[f"layers.{pop}.weight"].shape      # d: inputs, bias not counted
    k = W_post.shape[0]
    # The extended incoming matrix [W | b] (lib.alignment.extended).
    W_pre = A.incoming(ck, pop).numpy()

    G_in, G_out = (np.asarray(M, dtype=float) for M in A.grams(W_pre, W_post))
    iu = np.triu_indices(h, 1)

    def diag_share(G):
        dg = np.diag(G)
        return float(h * (dg.mean() ** 2 + dg.std() ** 2)
                     / np.linalg.norm(G) ** 2)

    ev = np.linalg.eigvalsh(G_in)
    ev = ev[ev > 0]
    #: The share of the layer's incoming energy inside the row space of
    #: ``W_post`` -- the only directions the next layer can read. When
    #: ``k >= h`` that row space is the whole of R^h and this is 1 by
    #: construction, which is the saturation the docstring predicts.
    V = np.linalg.svd(W_post, full_matrices=False)[2]
    seen = float(np.linalg.norm(V @ W_pre) ** 2 / np.linalg.norm(W_pre) ** 2)

    return {"h": int(h), "d": int(d), "k": int(k),
            "rho": float(np.corrcoef(G_in[iu], G_out[iu])[0, 1]),
            #: The share of pairs that share no input at all. Zero for every
            #: dense network, and the thing to check on the sparse end of the
            #: density sweep: when it is high, rho is a correlation over a
            #: vector that is mostly exact zeros, so it is still well defined
            #: but it is being carried by the few pairs that do overlap.
            "off_zero": float((G_in[iu] == 0).mean()),
            "pr_conn": float(ev.sum() ** 2 / (ev ** 2).sum() / h),
            "diag_in": diag_share(G_in), "diag_out": diag_share(G_out),
            "seen": seen,
            #: What the claim predicts those two diagonal shares should be,
            #: for a random matrix: pure architecture, no training in it.
            "diag_in_pred": float(d / (d + h - 1)),
            "diag_out_pred": float(k / (k + h - 1))}


KEYS = ("rho", "off_zero", "pr_conn", "diag_in", "diag_out", "seen",
        "diag_in_pred", "diag_out_pred")


def sweep(shapes):
    rows = []
    for hidden in shapes:
        per_seed = {"init": [], "trained": []}
        accs = []
        for seed in SEEDS:
            d = _run(tag(hidden, seed))
            eps = list(d["epochs"])
            for when, e in (("init", 0), ("trained", EPOCH)):
                ck = d["checkpoints"][eps.index(e)]
                per_seed[when].append([reading(ck, p) for p in (0, 1)])
            accs.append((d["train_acc"][EPOCH], d["test_acc"][EPOCH]))
        row = {"hidden": list(hidden),
               "train_acc": float(np.mean([a for a, _ in accs])),
               "test_acc": float(np.mean([b for _, b in accs]))}
        for when in ("init", "trained"):
            for pop in (0, 1):
                v = [s[pop] for s in per_seed[when]]
                for kk in KEYS:
                    row[f"{when}_pop{pop}_{kk}"] = float(
                        np.mean([x[kk] for x in v]))
                    row[f"{when}_pop{pop}_{kk}_sd"] = float(
                        np.std([x[kk] for x in v], ddof=1))
                row[f"pop{pop}_h"] = v[0]["h"]
                row[f"pop{pop}_k"] = v[0]["k"]
        rows.append(row)
    return rows


def degrees():
    """Connection density from the first hidden layer to the second.

    The shape is fixed at 512x128 throughout; the only thing that moves is how
    many of the 512 each of the 128 units is allowed to listen to.
    """
    rows = []
    for K in DEGREES:
        per_seed, accs = [], []
        for seed in SEEDS:
            d = _run(tag((512, 128), seed, K),
                     grid="fig5a_size" if K == DENSE else "fig5a_density")
            eps = list(d["epochs"])
            per_seed.append({w: [reading(d["checkpoints"][eps.index(e)], p)
                                 for p in (0, 1)]
                             for w, e in (("init", 0), ("trained", EPOCH))})
            accs.append((d["train_acc"][EPOCH], d["test_acc"][EPOCH]))
        row = {"K": int(K), "density": float(K) / 512.0,
               "train_acc": float(np.mean([a for a, _ in accs])),
               "test_acc": float(np.mean([b for _, b in accs]))}
        for when in ("init", "trained"):
            for pop in (0, 1):
                v = [s[when][pop] for s in per_seed]
                for kk in KEYS:
                    row[f"{when}_pop{pop}_{kk}"] = float(
                        np.mean([x[kk] for x in v]))
                    row[f"{when}_pop{pop}_{kk}_sd"] = float(
                        np.std([x[kk] for x in v], ddof=1))
        rows.append(row)
    return rows


def _corr(rows, x, y):
    a = np.array([r[x] for r in rows])
    b = np.array([r[y] for r in rows])
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(rk(a), rk(b))[0, 1])


def report(name, rows):
    print(f"\n=== {name} ===  mean over {len(SEEDS)} seeds, epoch {EPOCH}")
    print(f"{'shape':>12}{'test':>7}" + "".join(
        f"{c:>9}" for c in ("h0", "k0", "seen0", "rho0",
                            "h1", "k1", "seen1", "rho1")))
    for r in rows:
        print(f"{'%dx%d' % tuple(r['hidden']):>12}{r['test_acc']:>6.1f}%"
              f"{r['pop0_h']:>9d}{r['pop0_k']:>9d}"
              f"{100 * r['trained_pop0_seen']:>8.1f}%{r['trained_pop0_rho']:>+9.3f}"
              f"{r['pop1_h']:>9d}{r['pop1_k']:>9d}"
              f"{100 * r['trained_pop1_seen']:>8.1f}%{r['trained_pop1_rho']:>+9.3f}")

    print("\n  is the initial diagonal share pure architecture?  "
          "largest |measured - k/(k+h-1)| over the sweep:")
    for pop in (0, 1):
        gi = max(abs(r[f"init_pop{pop}_diag_in"] - r[f"init_pop{pop}_diag_in_pred"])
                 for r in rows)
        go = max(abs(r[f"init_pop{pop}_diag_out"] - r[f"init_pop{pop}_diag_out_pred"])
                 for r in rows)
        print(f"    layer {pop}:  G_in {gi:.4f}   G_out {go:.4f}")

    print("\n  what orders the trained alignment (Pearson, Spearman):")
    for pop in (0, 1):
        for x, lab in (("trained_pop%d_seen" % pop, "share seen by the next layer"),
                       ("trained_pop%d_pr_conn" % pop, "PR_conn/h"),
                       ("trained_pop%d_diag_out" % pop, "diagonal share of G_out")):
            p, sp = _corr(rows, x, f"trained_pop{pop}_rho")
            print(f"    layer {pop}  rho vs {lab:<30}{p:>+8.3f}{sp:>8.3f}")


def main():
    #: Namespaced, because ``figure.py`` merges every fig5*.json into one flat
    #: dict -- a key called "input" would collide with the first other file
    #: that ever wants one.
    out = {"size_seeds": list(SEEDS), "size_epoch": EPOCH,
           "degree_sweep": degrees(),
           "shape_sweep": sweep(SHAPE), "input_sweep": sweep(INPUT)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n=== connection density: 512 x 128, K of 512 h1 -> h2 ===  "
          f"mean over {len(SEEDS)} seeds, epoch {EPOCH}")
    print(f"{'K':>6}{'density':>9}{'rho h1':>9}{'rho h2':>9}"
          f"{'0 pairs':>9}{'seen h2':>9}{'PR/h h2':>9}{'train':>8}{'test':>7}")
    for r in out["degree_sweep"]:
        print(f"{r['K']:>6}{r['density']:>9.4f}"
              f"{r['trained_pop0_rho']:>+9.3f}{r['trained_pop1_rho']:>+9.3f}"
              f"{100 * r['trained_pop1_off_zero']:>8.1f}%"
              f"{100 * r['trained_pop1_seen']:>8.1f}%"
              f"{r['trained_pop1_pr_conn']:>9.3f}"
              f"{r['train_acc']:>7.1f}%{r['test_acc']:>6.1f}%")
    for x, lab in (("density", "density"),
                   ("trained_pop1_seen", "share seen by the classifier"),
                   ("trained_pop1_pr_conn", "PR_conn/h")):
        p, sp = _corr(out["degree_sweep"], x, "trained_pop1_rho")
        print(f"    h2  rho vs {lab:<30}{p:>+8.3f}{sp:>8.3f}")

    report("readout sweep: 512 x h2", out["shape_sweep"])
    report("input sweep: h1 x 128", out["input_sweep"])
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
