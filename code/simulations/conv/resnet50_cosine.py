"""Input-output alignment in a trained convolutional network.

Everything else in this project is MLPs on MNIST. The definitions carry over to
a convolution unchanged once the "neuron" is a **channel** and its two weight
vectors are its kernel slices (:mod:`lib.conv`). This measures a trained one:
ImageNet ResNet-50, from data/resnet50.

Three things make a convolutional reading different, and all three are
consequences of results already in the report rather than new machinery.

**BatchNorm is exactly the rescaling gauge.** It multiplies channel i by
``gamma_i / sqrt(var_i)``, which is the positive rescaling the cosine score is
blind to and the eigenspace overlap is not. So the raw kernel magnitudes are not
the usage, and every magnitude-sensitive number has to be computed with the
normalization folded in. Both versions are reported here, because the gap between
them *is* the size of the gauge.

**The subspace dimension has to be chosen.** A channel's outgoing vector has
``C2*k*k`` components, far more than the channel count, so the MLP's
``k = min(d_out, h)`` collapses to h and the overlap is 1 against a chance level
of 1. :func:`lib.conv.effective_rank` uses the participation ratio of the
outgoing spectrum instead.

**Only within-block pairs are measured.** A bottleneck is
``conv1 -> conv2 -> conv3``, giving two consecutive channel populations; the step
out of the block is crossed by the residual path, which carries signal no kernel
accounts for.

The control is a matched untrained network: the same kernel shapes drawn fresh
from the original ResNet scheme (He normal, fan-out), with unit normalization gains. That is the
comparison the report needs -- not "is the number large" but "is it larger than
the same architecture before it learned anything".

    python code/simulations/conv/resnet50_cosine.py
"""

from __future__ import annotations

import json, os, sys
import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]
from lib.alignment import alignment_and_participation, cos_gram
from lib.config import PROJECT_ROOT, processed_json
from lib.conv import (centre_tap, effective_rank, hf_resnet_pairs, load_state,
                      population_from_weights, untrained_like)
from lib.subspace import subspace_metrics
from lib.similarity import safe_corr, upper_triangular

NAME = "resnet50_cosine"
#: Hugging Face ``microsoft/resnet-50``, downloaded into ``data/resnet50/``.
LOCAL = os.path.join(PROJECT_ROOT, "data", "resnet50", "model.safetensors")
#: The seed of the matched untrained control.
SEED = 0


def null_z(W_pre, W_post, n: int = 200, seed: int = 0) -> tuple[float, float]:
    """One-sided relabelling null for the cosine score: (s.d., z).

    Permuting the outgoing channel index preserves both similarity structures
    exactly and destroys only the correspondence between them -- the same control
    the MLP sections use.
    """
    A_in = upper_triangular(cos_gram(W_pre).numpy())
    C_out = cos_gram(np.asarray(W_post).T).numpy()
    h = C_out.shape[0]
    iu = np.triu_indices(h, 1)
    obs = safe_corr(A_in, C_out[iu])
    rng = np.random.default_rng(seed)
    draws = np.empty(n)
    for i in range(n):
        p = rng.permutation(h)
        draws[i] = safe_corr(A_in, C_out[np.ix_(p, p)][iu])
    sd = float(draws.std())
    return sd, float((obs - draws.mean()) / sd) if sd > 0 else float("nan")


def measure(q, fold_norm: bool = True) -> dict:
    W_pre, W_post = population_from_weights(q["W_pre"], q["W_post"],
                                            q["gain"] if fold_norm else None)
    m = alignment_and_participation(W_pre, W_post)
    k = effective_rank(W_post.T @ W_post)
    sm = subspace_metrics(W_pre, W_post, k=k)
    sd, z = null_z(W_pre, W_post)
    return {"name": q["name"], "stage": q["stage"], "block": q["block"],
            "position": q["position"], "channels": q["channels"],
            "r": m["r"], "r_q": m["r_q"], "r1": m["r1"],
            "participation": m["participation"], "snr_in": m["snr_in"],
            "k_eff": k, "overlap": sm["overlap"], "overlap_chance": k / q["channels"],
            "null_sd": sd, "z": z}


def main():
    path = LOCAL
    if not os.path.exists(path):
        sys.exit(f"No ResNet checkpoint at {LOCAL}.")
    print(f"checkpoint: {path}")
    sd = load_state(path)
    pairs = hf_resnet_pairs(sd)
    if not pairs:
        sys.exit("No within-block convolution pairs found -- unexpected layout.")
    print(f"{len(pairs)} within-block channel populations "
          f"({len(pairs) // 2} bottleneck blocks)\n")

    trained = [measure(q) for q in pairs]
    raw = [measure(q, fold_norm=False) for q in pairs]
    control = [measure(q) for q in untrained_like(pairs, SEED)]
    centre = [measure(q) for q in centre_tap(pairs)]
    centre_ctl = [measure(q) for q in centre_tap(untrained_like(pairs, SEED))]

    hdr = (f"{'population':<22}{'C':>5}{'r':>9}{'z':>7}{'r_q':>9}{'r1':>8}"
           f"{'p':>6}{'k':>5}{'overlap':>9}{'chance':>8}")
    print(hdr)
    for t in trained:
        print(f"{t['name']:<22}{t['channels']:>5}{t['r']:>+9.3f}{t['z']:>+7.0f}"
              f"{t['r_q']:>+9.3f}{t['r1']:>+8.3f}{t['participation']:>6.2f}"
              f"{t['k_eff']:>5}{t['overlap']:>9.3f}{t['overlap_chance']:>8.3f}")

    def agg(rows, key):
        return float(np.mean([r[key] for r in rows]))

    print("\n                        r        z      r_q       r1        p   overlap  (chance)")
    for lab, rows in (("trained, BN folded", trained), ("trained, raw kernels", raw),
                      ("trained, centre tap", centre),
                      ("untrained control", control),
                      ("untrained, centre tap", centre_ctl)):
        print(f"  {lab:<22}{agg(rows,'r'):>+7.3f}{agg(rows,'z'):>+9.0f}"
              f"{agg(rows,'r_q'):>+9.3f}{agg(rows,'r1'):>+9.3f}"
              f"{agg(rows,'participation'):>9.2f}{agg(rows,'overlap'):>10.3f}"
              f"{agg(rows,'overlap_chance'):>10.3f}")

    n_sig = sum(1 for t in trained if t["z"] > 3)
    n_sig_c = sum(1 for t in centre if t["z"] > 3)
    print(f"\n{n_sig} of {len(trained)} populations clear z = +3; "
          f"{sum(1 for c in control if c['z'] > 3)} of {len(control)} in the control")
    print(f"with every spatial extent removed (centre tap): {n_sig_c} of "
          f"{len(centre)} still clear z = +3, "
          f"{sum(1 for c in centre_ctl if c['z'] > 3)} of {len(centre_ctl)} "
          f"in its matched control -- so the alignment is channel structure, "
          f"not locality")

    out = {"checkpoint": "data/resnet50/model.safetensors",
           "n_populations": len(pairs),
           "trained": trained, "raw_kernels": raw, "untrained": control,
           "centre_tap": centre, "centre_tap_untrained": centre_ctl,
           "n_significant_centre_tap": n_sig_c,
           "summary": {lab: {k: agg(rows, k) for k in
                             ("r", "z", "r_q", "r1", "participation", "overlap",
                              "overlap_chance", "snr_in")}
                       for lab, rows in (("trained", trained), ("raw_kernels", raw),
                                         ("untrained", control),
                                         ("centre_tap", centre),
                                         ("centre_tap_untrained", centre_ctl))},
           "n_significant": n_sig}

    dest = processed_json("fig5", NAME)
    with open(dest, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
