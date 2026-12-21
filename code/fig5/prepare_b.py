"""Figure 5b -- what disturbs the alignment and what it shrugs off.

Three manipulations of the same 512x128 ReLU network, each asking whether the
neuron-wise alignment survives something the network was never built for:

    the pixels   log-normal intensity distributions imposed on MNIST with the
                 rank order of the pixels left intact, sigma = 0.5 .. 3. A test
                 of the *input's* shape.
    the weights  ``entry-s``, log-normal weight magnitudes at the same six
                 sigmas, every arm rescaled to the default's standard
                 deviation. The same question asked of the other side of the
                 layer, at fixed scale, so it is a test of shape alone.
    their size   ``@c``, which multiplies every weight of the sigma = 2
                 log-normal start by c. The separate question the two above
                 cannot ask.

All three are ReLU only. Whether a *nonlinearity* is needed is Figure 4's
question and is answered there.

Self-contained on purpose. This reads the checkpoints directly and writes its
own namespaced keys, so panel b can be rebuilt without any other panel's runs.

    python code/simulations/mlp/train_grid.py --grid inputdist     --epochs 20 \\
        --save-every 20 --seeds 0 1 2 3 4      # and init, init_scale
    python code/fig5/prepare_b.py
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

OUT = os.path.join(_ROOT, "processed", "fig5", "fig5b.json")
RUNS = os.path.join(_ROOT, "runs", "mlp")

#: One activation. This panel asks what a disturbance does to a network that
#: aligns, not which networks align.
ACTS = ("relu",)
SEEDS = (0, 1, 2, 3, 4)
POP = 1                      # the 128-unit layer, where the readout is 10-d
#: Figure 2's clock, which panels a and b are also on. The runs are trained to
#: exactly this, so the last checkpoint is the one read.
EPOCH = 20
SHAPE = "512_128"

#: Log-normal only, on one grid of shape parameters shared by the two sides of
#: the layer, so the pixel sweep and the weight sweep span the same nominal
#: skewness.
SIGMAS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
#: The run names of the pixel remaps at each sigma; three of them predate the
#: ``lognormal-<sigma>`` spelling.
PIXEL_NAME = {0.5: "lognormal-0.5", 1.0: "lognormal", 1.5: "lognormal-1.5",
              2.0: "lognormal_heavy", 2.5: "lognormal-2.5",
              3.0: "lognormal_extreme"}
PIXELS = tuple(PIXEL_NAME[s] for s in SIGMAS)
PIXEL_SIGMA = {v: k for k, v in PIXEL_NAME.items()}
INITS = tuple(f"entry-{s:g}" for s in SIGMAS)
#: The size of the initialisation, from the log-normal start at sigma = 2.
SCALE_SHAPES = (("entry-2", "log-normal"),)
SCALES = (1.0, 2.0, 4.0, 8.0)


def _tag(act="relu", init="rnd", dist="none"):
    t = f"{SHAPE}-{act}-origin-{init.replace('@', 'x')}-s%d-e{EPOCH}"
    return t + ("" if dist == "none" else f"-{dist}")


def _training(tag):
    path = os.path.join(RUNS, tag, "training.pth")
    if not os.path.exists(path):
        return None
    return torch.load(path, weights_only=False)


def _tags(pattern):
    """The runs of ``pattern`` that exist, or ``[]`` -- never a partial set.

    A sweep arm averaged over whichever seeds happened to finish is a silent
    change of n between neighbouring points on the same curve, so an arm is
    either complete or absent.
    """
    got = [pattern % s for s in SEEDS]
    return got if all(os.path.exists(os.path.join(RUNS, t, "training.pth"))
                      for t in got) else []


def _ck(d, epoch):
    eps = list(d["epochs"])
    if epoch not in eps:
        raise KeyError(f"no checkpoint at epoch {epoch}: {eps}")
    return d["checkpoints"][eps.index(epoch)]


#: Every alignment number in this figure is the *quadratic* pair correlation --
#: Pcor over the off-diagonal of ``G_in = W_pre W_pre^T`` against
#: ``G_out = W_post^T W_post``, the definition Figures 2 and 3 use.
def _reading(ck):
    # The extended incoming matrix [W | b] (lib.alignment.extended).
    W_pre = np.concatenate([ck[f"layers.{POP}.weight"].double().numpy(),
                            ck[f"layers.{POP}.bias"].double().numpy()[:, None]],
                           axis=1)
    W_post = ck[f"layers.{POP + 1}.weight"].double().numpy()
    G_in = W_pre @ W_pre.T
    G_out = W_post.T @ W_post
    i, j = np.triu_indices(G_in.shape[0], k=1)
    ev = np.linalg.eigvalsh(G_in)
    ev = ev[ev > 0]
    return {"pcor": float(np.corrcoef(G_in[i, j], G_out[i, j])[0, 1]),
            "pr_in_frac": float(ev.sum() ** 2 / (ev ** 2).sum()
                                / W_pre.shape[0])}


def _shape_stats(v):
    """Skew, excess kurtosis and p99/p50 of a one-dimensional sample."""
    from scipy import stats as sps
    v = np.asarray(v, dtype=float)
    return {"skew": float(sps.skew(v)),
            "kurtosis": float(sps.kurtosis(v)),
            "tail_ratio": float(np.percentile(v, 99) / np.percentile(v, 50))}


def arm(pattern, extra=None):
    """One point on a curve: both readings over seeds, plus accuracy.

    ``extra(ck0)`` is anything measured on the *initial* weights -- the shape of
    the initialisation, which is what the two heavy-tail plots put on their x
    axes, and which no trained checkpoint can report.
    """
    tags = _tags(pattern)
    if not tags:
        return None
    ds = [_training(t) for t in tags]
    out = {"n_seeds": len(tags)}
    for which, ep in (("initial", 0), ("trained", EPOCH)):
        rows = [_reading(_ck(d, ep)) for d in ds]
        for k in rows[0]:
            out[f"{k}_{which}"] = float(np.mean([r[k] for r in rows]))
            out[f"{k}_{which}_sd"] = float(np.std([r[k] for r in rows], ddof=1))
    for key, series in (("train_acc", "train_acc"), ("test_acc", "test_acc")):
        v = [float(d[series][list(d["epochs"]).index(EPOCH)]) for d in ds]
        out[key] = float(np.mean(v))
        out[key + "_sd"] = float(np.std(v, ddof=1))
    if extra is not None:
        per = [extra(_ck(d, 0)) for d in ds]
        for k in per[0]:
            out[k] = float(np.mean([p[k] for p in per]))
    return out


#: Raw skewness is useless on a weight matrix: every mode draws signs
#: symmetrically, so a log-normal *magnitude* still gives skew ~ 0. The skew of
#: |W| is the honest version, and p99/p50 of |W| is the same statistic the
#: pixel plot uses on the other side of the layer.
def _init_shape(ck):
    from lib.subspace import neuron_usage
    W = ck[f"layers.{POP}.weight"].double().numpy()
    a = np.abs(W.ravel())
    return {"weight_skew_abs": _shape_stats(a)["skew"],
            "weight_tail": float(np.percentile(a, 99) / np.percentile(a, 50)),
            "weight_sd": float(W.std()),
            "usage_pr_frac_initial": float(neuron_usage(
                np.concatenate([W, ck[f"layers.{POP}.bias"].double().numpy()
                                [:, None]], axis=1),
                ck[f"layers.{POP + 1}.weight"].double().numpy())
                ["usage_pr_frac"])}


def pixel_stats():
    """The imposed intensity distributions, measured on the training images."""
    from lib.data import build_intensity_lut, mnist_datasets
    train, _ = mnist_datasets()
    imgs = train.data.numpy()
    out = []
    for kind in PIXELS:
        vals = build_intensity_lut(imgs, kind)[imgs.reshape(-1)]
        out.append({"name": kind, "sigma": PIXEL_SIGMA[kind],
                    **_shape_stats(vals[vals > 0])})
    return out


def pixel_sweep():
    out = []
    for act in ACTS:
        for dist in PIXELS:
            v = arm(_tag(act=act, dist=dist))
            if v:
                out.append({"name": dist, "sigma": PIXEL_SIGMA[dist],
                            "activation": act, **v})
    return out


def init_sweep():
    out = []
    for act in ACTS:
        for mode in INITS:
            v = arm(_tag(act=act, init=mode), extra=_init_shape)
            if v:
                out.append({"activation": act, "init": mode,
                            "sigma": float(mode.split("-", 1)[1]), **v})
    return out


def scale_sweep():
    out = []
    for mode, name in SCALE_SHAPES:
        for c in SCALES:
            m = mode if c == 1.0 else f"{mode}@{c:g}"
            v = arm(_tag(init=m), extra=_init_shape)
            if v:
                out.append({"shape": name, "scale": c, **v})
    return out


def report(out):
    px = {p["name"]: p["skew"] for p in out["pixels_c"]}
    print(f"\n=== pixels ===  mean over {len(SEEDS)} seeds, epoch {EPOCH}, "
          f"layer {POP}")
    print(f"{'distribution':>18}{'skew':>8}{'p99/p50':>9}" + "".join(
        f"{a:>12}" for a in ACTS))
    stats = {p["name"]: p for p in out["pixels_c"]}
    got = {(r["activation"], r["name"]): r for r in out["pixel_q_c"]}
    for dist in PIXELS:
        line = (f"{dist:>18}{px[dist]:>8.2f}"
                f"{stats[dist]['tail_ratio']:>9.1f}")
        for a in ACTS:
            r = got.get((a, dist))
            line += ("%+7.3f %4.1f%%" % (r["pcor_trained"], r["test_acc"])
                     if r else f"{'--':>12}")
        print(line)

    print("\n=== weight shape (entry-s, rescaled to the default sd) ===")
    print(f"{'init':>12}{'skew|W|':>9}{'p99/p50':>9}" + "".join(
        f"{a:>12}" for a in ACTS))
    got = {(r["activation"], r["init"]): r for r in out["init_q_c"]}
    for mode in INITS:
        r0 = next((got[(a, mode)] for a in ACTS if (a, mode) in got), None)
        if r0 is None:
            continue
        line = (f"{mode:>12}{r0['weight_skew_abs']:>9.1f}"
                f"{r0['weight_tail']:>9.1f}")
        for a in ACTS:
            r = got.get((a, mode))
            line += ("%+7.3f %4.1f%%" % (r["pcor_trained"], r["test_acc"])
                     if r else f"{'--':>12}")
        print(line)

    print("\n=== weight size (@c, ReLU) ===")
    print(f"{'start':>12}{'scale':>7}{'w sd':>8}{'PR_use/h':>10}"
          f"{'rho':>9}{'test':>8}")
    for r in out["scale_q_c"]:
        print(f"{r['shape']:>12}{'x%g' % r['scale']:>7}{r['weight_sd']:>8.4f}"
              f"{r['usage_pr_frac_initial']:>10.3f}"
              f"{r['pcor_trained']:>+9.3f}{r['test_acc']:>7.1f}%")


def main():
    out = {"c_seeds": list(SEEDS), "c_epoch": EPOCH, "c_pop": POP,
           "pixels_c": pixel_stats(),
           "pixel_q_c": pixel_sweep(),
           "init_q_c": init_sweep(),
           "init_names_c": list(INITS),
           "scale_q_c": scale_sweep()}
    missing = [(len(ACTS) * len(PIXELS), len(out["pixel_q_c"]), "inputdist"),
               (len(ACTS) * len(INITS), len(out["init_q_c"]), "init"),
               (len(SCALE_SHAPES) * len(SCALES), len(out["scale_q_c"]),
                "init_scale")]
    untrained = [(want, have, grid) for want, have, grid in missing
                 if have < want]
    for want, have, grid in untrained:
        print(f"  {grid}: {have}/{want} arms -- the rest are untrained\n"
              f"    python code/simulations/mlp/train_grid.py --grid "
              f"{grid} --epochs {EPOCH} --save-every {EPOCH} "
              f"--seeds {' '.join(str(s) for s in SEEDS)}")
    if untrained:
        sys.exit("fig5b.json not written: train the runs above first.")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    report(out)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
