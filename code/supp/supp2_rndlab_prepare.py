"""Supplementary Figure 2's data -- both orders under random labels, at three moments.

    python code/supp/supp2_rndlab_prepare.py

Figure 3b follows the random-label control as curves: local alignment rises to
a peak and then decays while the network memorises. This takes the clouds those
curves summarise at the three moments that matter -- initialisation, the peak,
and the end of training at epoch 100 -- for both hidden layers: hidden 1, and
hidden 2, the layer Figure 3b draws. All on seed 0, the network Figure 2 draws.

The peak epochs are not chosen here. They are read from Figure 3's data
(``rndlab_peak``), where each is the argmax of that layer's five-seed mean --
epoch 8 for hidden 1, 14 for hidden 2, the one panel b marks with a dot.

Beside the clouds, each layer's two alignments over all 100 epochs, every
seed of Figure 3b's five: ``r`` and ``rho`` read exactly as the scatters read
them, so the seed-0 trace passes through the three boxes' numbers.

Writes ``processed/supp2/supp2.json``. Needs Figure 3's data,
``processed/fig3/fig3.json`` (``code/fig3/prepare.py``).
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

from fig2 import prepare as P                                    # noqa: E402
from fig3.prepare import OUT as FIG3, SEEDS                      # noqa: E402

TAG = "512_128-relu-rndlab-rnd-s{}-e100"
RUN = TAG.format(0)
LAYERS = (0, 1)            # hidden 1, then hidden 2 as in Figure 3b
END = 100
OUT = os.path.join(_ROOT, "processed", "supp2", "supp2.json")


def _load(tag):
    return torch.load(os.path.join(_ROOT, "runs", "mlp", tag,
                                   "training.pth"),
                      map_location="cpu", weights_only=False)


def trajectories(seeds=SEEDS):
    """``r`` and ``rho`` at every checkpoint, per seed, for both layers.

    Both by the scatters' own arithmetic (``P.first_order_r``, and the Pearson
    over upper-triangle Gram entries of ``P.scatter``), so a trace and a box
    can never disagree.
    """
    out = {str(layer): {"first": [], "second": []} for layer in LAYERS}
    epochs = None
    for seed in seeds:
        t = _load(TAG.format(seed))
        epochs = list(t["epochs"])
        for layer in LAYERS:
            first, second = [], []
            for st in t["checkpoints"]:
                pre, post = P.layer_pair(st, layer)
                first.append(round(P.first_order_r(pre, post), 5))
                x, y = (P.upper(M) for M in P.grams(pre, post))
                second.append(round(float(np.corrcoef(x, y)[0, 1]), 5))
            out[str(layer)]["first"].append(first)
            out[str(layer)]["second"].append(second)
    return epochs, out


def main():
    peaks = json.load(open(FIG3))["rndlab_peak"]
    t = _load(RUN)
    epochs = list(t["epochs"])
    rng = np.random.default_rng(0)
    out = {"run": RUN, "layers": []}
    for layer in LAYERS:
        peak = int(peaks[str(layer)]["epoch"])
        moments = []
        for name, ep in (("init", 0), ("peak", peak), ("end", END)):
            pre, post = P.layer_pair(t["checkpoints"][epochs.index(ep)],
                                     layer)
            moments.append({
                "name": name, "epoch": ep,
                "train_acc": float(t["train_acc"][ep]),
                "first": P.scatter_first(pre, post),
                "second": P.scatter(pre, post, rng)})
        out["layers"].append({"layer": layer, "moments": moments})
    out["seeds"] = list(SEEDS)
    out["traj_epochs"], traj = trajectories()
    for lay in out["layers"]:
        lay["trajectory"] = traj[str(lay["layer"])]
        # Seed 0's trace passes through the boxes' numbers.
        for m in lay["moments"]:
            i = out["traj_epochs"].index(m["epoch"])
            assert abs(lay["trajectory"]["second"][0][i]
                       - m["second"]["r"]) < 1e-4
            assert abs(lay["trajectory"]["first"][0][i]
                       - m["first"]["r"]) < 1e-4

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    # Removed first: the SMB share does not always truncate on "w".
    if os.path.exists(OUT):
        os.remove(OUT)
    with open(OUT, "w") as fh:
        json.dump(out, fh)
    print(f"run {RUN}   peak epochs from Figure 3's data")
    for lay in out["layers"]:
        for m in lay["moments"]:
            print(f"  hidden {lay['layer'] + 1}  {m['name']:<5} epoch"
                  f" {m['epoch']:3d}  train acc {m['train_acc']:5.1f}%"
                  f"   r {m['first']['r']:+.3f}   rho {m['second']['r']:+.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
