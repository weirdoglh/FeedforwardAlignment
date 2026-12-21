"""Supplementary Figure 3's data -- second order under direct random feedback.

    python code/supp/supp3_dfa_prepare.py

Figure 3c reports one number per reading at epoch 20: under direct random
feedback (DFA, written as the three-factor rule ``eprop-deriv``) the incoming
similarity ``G_in`` aligns with the feedback matrix's ``G_B = B^T B`` and much
less with the forward ``G_out``. This takes the clouds those numbers come from,
for both hidden layers, at three moments: initialisation, epoch 1 -- where the
alignment with ``G_B`` jumps to its plateau in both layers -- and epoch 20, the
end of training and Figure 3c's clock. Seed 0.

For hidden layer ``k`` the incoming matrix is ``layers.k``, the forward
outgoing one ``layers.k+1``, and the feedback matrix ``feedback_{k+1}``, which
carries the output error straight to that layer: 10 x 512 for hidden 1, 10 x
128 for hidden 2. It is stored in every checkpoint and never trained. It has
the forward outgoing matrix's orientation (outputs x units), so
``fig2.prepare.scatter`` reads it exactly as it reads ``W_out``.

Beside the clouds, both readings over all 20 epochs for every seed of Figure
3c's ten, copied from the feedback-alignment summary (``r_q`` against
``G_out``, ``r_q_fb`` against ``G_B``); seed 0's trace is checked against the
boxes' numbers.

Writes ``processed/supp3/supp3.json``.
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
from lib.config import processed_json                             # noqa: E402

RUN = "512_128-relu-origin-rnd-s0-e20-eprop-deriv"
#: The same arm in the feedback-alignment summary, which keeps every seed.
ARM = "relu|eprop-deriv"
LAYERS = (0, 1)
EPOCHS = (0, 1, 20)
OUT = os.path.join(_ROOT, "processed", "supp3", "supp3.json")


def main():
    t = torch.load(os.path.join(_ROOT, "runs", "mlp", RUN,
                                "training.pth"),
                   map_location="cpu", weights_only=False)
    epochs = list(t["epochs"])
    rng = np.random.default_rng(0)
    out = {"run": RUN, "layers": []}
    for layer in LAYERS:
        moments = []
        B0 = t["checkpoints"][0][f"feedback_{layer + 1}"].numpy()
        for ep in EPOCHS:
            st = t["checkpoints"][epochs.index(ep)]
            B = st[f"feedback_{layer + 1}"].numpy().astype(np.float64)
            assert np.array_equal(B, B0), "the feedback matrix moved"
            pre, post = P.layer_pair(st, layer)     # [W | b], and W_post
            moments.append({
                "epoch": ep, "test_acc": float(t["test_acc"][ep]),
                "out": P.scatter(pre, post, rng),
                "fb": P.scatter(pre, B, rng)})
        out["layers"].append({"layer": layer, "moments": moments})

    fb = json.load(open(processed_json("fig3", "feedback_alignment")))
    out["traj_epochs"] = list(fb["epochs"])
    out["seeds"] = list(fb["seeds"])
    for lay in out["layers"]:
        tr = fb["runs"][ARM]["trajectory"][str(lay["layer"] + 1)]
        lay["trajectory"] = {"out": tr["r_q"], "fb": tr["r_q_fb"]}
        for m in lay["moments"]:
            i = out["traj_epochs"].index(m["epoch"])
            for key in ("out", "fb"):
                assert abs(lay["trajectory"][key][0][i] - m[key]["r"]) < 1e-3

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    # Removed first: the SMB share does not always truncate on "w".
    if os.path.exists(OUT):
        os.remove(OUT)
    with open(OUT, "w") as fh:
        json.dump(out, fh)
    print(f"run {RUN}")
    for lay in out["layers"]:
        for m in lay["moments"]:
            print(f"  hidden {lay['layer'] + 1}  epoch {m['epoch']:2d}"
                  f"  test acc {m['test_acc']:5.1f}%"
                  f"   rho(G_in, G_out) {m['out']['r']:+.3f}"
                  f"   rho(G_in, G_B) {m['fb']['r']:+.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
