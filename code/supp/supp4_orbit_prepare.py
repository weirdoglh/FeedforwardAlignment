"""Supplementary Figure 4's data -- the clouds behind Figure 4b, for a sigmoid
and a linear network.

    python code/supp/supp4_orbit_prepare.py      # needs fig4/orbit.json

Figure 4b shows one ReLU network's ``G_in`` and ``G_out`` in four bases of its
128-unit second hidden layer and prints the local alignment ``rho`` under each.
``rho`` is the correlation of the two matrices' off-diagonal entries over the
layer's pairs, so this keeps those entries themselves, as Figure 2's scatter
draws them, at the same four points of the orbit:

    neuron   Q = I, the basis training left the layer in
    random   a Haar-random rotation
    max      the end of the gradient ascent on rho over ``Q = exp(M - M^T)``
    min      the end of the gradient descent

and does the same for a *linear* network, for which every one of the four is
the same function.

Each activation's network is chosen as Figure 4b chooses its own
(``fig4.prepare.representative_seed``, generalised to the activation): the
search seed whose accuracy curve along the orbit lies nearest the mean of all
ten. For the linear network the accuracy is flat along the whole orbit, so
every seed is equally near the mean curve, and the nearest by r.m.s. is the one
taken; nothing in the clouds depends on which.

Writes ``processed/supp4/supp4.json``.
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

from fig2 import prepare as P2                                   # noqa: E402
from fig4 import orbit as O                                      # noqa: E402
from fig4 import prepare as P4                                   # noqa: E402
from lib import alignment as A                                   # noqa: E402

ACTS = ("sigmoid", "identity")
BASES = P4.BASES
OUT = os.path.join(_ROOT, "processed", "supp4", "supp4.json")


def representative_seed(act):
    """``fig4.prepare.representative_seed`` for any activation."""
    o = json.load(open(O.OUT))["orbit"][act]
    a = np.asarray(o["acc_seed"])
    rms = np.sqrt(((a - a.mean(0)) ** 2).mean(1))
    k = int(np.argmin(rms))
    return int(o["seeds"][k]), float(rms[k])


def network(act):
    seed, rms = representative_seed(act)
    d = O._training(O.tag(act, seed))
    ck = d["checkpoints"][list(d["epochs"]).index(O.EPOCH)]
    W = [ck[f"layers.{i}.weight"].double() for i in range(3)]
    b = [ck[f"layers.{i}.bias"].double() for i in range(3)]
    X, y = O._test_set()
    f = O.FN[act]
    pop = O.POP
    h1 = f(X @ W[0].T + b[0])
    W_pre, W_post, b_pre = W[pop], W[pop + 1], b[pop]
    # Every reading on the extended incoming matrix [W | b], as Figure 4.
    E_pre = torch.cat([W_pre, b_pre[:, None]], dim=1)
    h = W_pre.shape[0]

    @torch.no_grad()
    def read(Q):
        z = f(h1 @ (Q @ W_pre).T + Q @ b_pre) @ (W_post @ Q.T).T + b[2]
        return (float(A.pair(*A.grams(Q @ E_pre, W_post @ Q.T))),
                float((z.argmax(1) == y).double().mean() * 100))

    Q_max, _ = P4.searched(E_pre, W_post, +1, read)
    Q_min, _ = P4.searched(E_pre, W_post, -1, read)
    Qs = {"neuron": torch.eye(h, dtype=torch.float64),
          "random": P4.haar_rotation(h, 4000 + seed),
          "max": Q_max, "min": Q_min}

    rng = np.random.default_rng(0)
    out = {"act": act, "run": O.tag(act, seed), "seed": seed, "seed_rms": rms,
           "bases": {}}
    for name in BASES:
        Q = Qs[name]
        rho, acc = read(Q)
        cloud = P2.scatter(Q @ E_pre, W_post @ Q.T, rng)
        gi, go = A.grams(Q @ E_pre, W_post @ Q.T)
        assert abs(cloud["r"] - rho) < 1e-9, (act, name, cloud["r"], rho)
        out["bases"][name] = {"rho": rho, "test_acc": acc,
                              "ka": float(A.kernel_alignment(gi, go)),
                              "cloud": cloud}
    return out


def main():
    nets = [network(a) for a in ACTS]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        os.remove(OUT)
    with open(OUT, "w") as fh:
        json.dump({"epoch": O.EPOCH, "pop": O.POP, "bases": list(BASES),
                   "networks": nets}, fh)
    for n in nets:
        print(f"{n['run']}  (r.m.s. from the mean accuracy curve "
              f"{n['seed_rms']:.2f})")
        for name in BASES:
            r = n["bases"][name]
            print(f"  {name:<7} rho {r['rho']:+.3f}   KA {r['ka']:.4f}   "
                  f"test {r['test_acc']:5.1f}%")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
