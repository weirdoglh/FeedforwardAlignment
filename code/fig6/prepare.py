"""Figure 6's top row: the three inits themselves, at five hidden layers, every
seed, into ``processed/fig6/init.json``. No run is read: the networks are
rebuilt by ``deep.init``, and the activity-matched arm is calibrated on the
first 2000 MNIST training images (``deep.calib_batch``), downloaded into
``data/`` if they are not there.

    python code/fig6/prepare.py

Per arm: ``r`` and ``rho`` per hidden layer and the RMS output per layer
(hidden layers, then the logits), each seeds x layers; and seed 0's Grams
``[G_in, G_out]`` of the first ``GRAM_N`` neurons of hidden layer
``GRAM_K + 1``, whose off-diagonal panel a draws.
"""

from __future__ import annotations

import json
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from lib import alignment as A                                   # noqa: E402
from lib.config import processed_json                            # noqa: E402
from fig6 import deep as D                                       # noqa: E402

OUT = processed_json("fig6", "init")
#: The depth of the inits drawn.
INIT_L = 5
#: Hidden 5, where seed 0's matched gain is largest (g = 1.38), so the
#: level of its G_in (g^2 = 1.9 times permuted's) shows.
GRAM_K, GRAM_N = 4, 8


def init_stats():
    X = D.calib_batch()
    out = {"depth": INIT_L, "gram_layer": GRAM_K, "gram_n": GRAM_N,
           "seeds": list(D.ALL_SEEDS), "arms": {}}
    for arm in D.ARMS:
        r, rho, rms = [], [], []
        for s in D.ALL_SEEDS:
            model = D.init(arm, s, D.widths(INIT_L))
            sd = model.state_dict()
            gs = [A.grams(A.incoming(sd, k), sd[f"layers.{k + 1}.weight"])
                  for k in range(INIT_L)]
            r.append([float(A.strength(gi, go)) for gi, go in gs])
            rho.append([float(A.pair(gi, go)) for gi, go in gs])
            rms.append(D.layer_rms(model, X))
            if s == 0:
                grams = [g[:GRAM_N, :GRAM_N].double().numpy().tolist()
                         for g in gs[GRAM_K]]
        out["arms"][arm] = {"r": r, "rho": rho, "rms": rms, "grams": grams}
    return out


def main():
    out = init_stats()
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
