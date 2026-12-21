"""Figure 4b's data -- one network's Grams under a change of basis.

    python code/fig4/prepare.py
    python code/fig4/prepare.py --seeds   # panel b's mean and s.d. over seeds

``orbit.py`` searches the orbit of the hidden basis, ``W_pre -> Q W_pre``,
``W_post -> W_post Q^T``, ``b_pre -> Q b_pre``, and Figure 4d plots what the
local and the global alignment do along it. This keeps the matrices themselves, for one
network, at four points of that orbit:

    neuron   Q = I, the basis training left the layer in
    random   a Haar-random rotation -- Figure 2's randomised test at full
             strength, which moves rho by less than 0.01 at this width
    max      the end of the gradient *ascent* on rho over ``Q = exp(M - M^T)``
    min      the end of the gradient *descent*

The search is ``orbit.py``'s own (``fig4.orbit``: Adam, 1200 steps, learning
rate 0.02, from ``Q = I``), run once each way on seed 0. Every ``Q`` conjugates
both Grams, so rho moves and KA cannot; the test accuracy is the network's at
that ``Q``, through ReLU, so it says what each basis costs the function.

The network is one seed of Figure 4's ReLU arm, ``512_128-relu-origin-rnd-s*-e20``,
read on its 128-unit second hidden layer at epoch 20: the search seed whose
accuracy curve along the orbit lies nearest the mean of all of them
(``representative_seed``), so the one network panel b shows is a typical one.

Writes ``processed/fig4/fig4.json`` (readings) and ``fig4.npz`` (the
four pairs of 128 x 128 Grams, each pair ordered by its own ``G_in``'s leading
eigenvector -- a relabelling, which changes neither reading).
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

from fig4 import orbit as PA                                    # noqa: E402
from lib import alignment as A                                   # noqa: E402

ACT, POP = "relu", PA.POP
BASES = ("neuron", "random", "max", "min")
OUT_DIR = os.path.join(_ROOT, "processed", "fig4")
OUT = os.path.join(OUT_DIR, "fig4.json")
OUT_NPZ = os.path.join(OUT_DIR, "fig4.npz")


def representative_seed():
    """The search seed whose ReLU accuracy curve lies nearest the mean.

    Panel d draws the mean over the search seeds; panel b shows one
    network, so it should be a typical one. Nearest is the smallest r.m.s.
    distance, over the common rho grid, between the seed's accuracy curve and
    the mean of all of them -- read from ``orbit.json``, so it cannot drift
    from the curve it is compared with.
    """
    o = json.load(open(PA.OUT))["orbit"][ACT]
    a = np.asarray(o["acc_seed"])
    rms = np.sqrt(((a - a.mean(0)) ** 2).mean(1))
    k = int(np.argmin(rms))
    return int(o["seeds"][k]), float(rms[k]), rms.round(2).tolist()


def haar_rotation(h, seed):
    """A uniformly random rotation of ``R^h``: QR of a Gaussian, signs fixed so
    the draw is Haar, and one column flipped if needed so ``det Q = +1``."""
    g = np.random.default_rng(seed)
    Q, R = np.linalg.qr(g.standard_normal((h, h)))
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return torch.as_tensor(Q, dtype=torch.float64)


def searched(E_pre, W_post, sign, read):
    """``orbit.py``'s search, one direction: ``sign=+1`` ascends rho.

    Returns the final ``Q`` and the path to it, ``read(Q)`` every
    ``ORBIT_STEPS // ORBIT_REC`` steps from ``Q = I`` to the final ``Q``
    inclusive -- in step order, so the path ends exactly at the basis returned.
    """
    h = E_pre.shape[0]
    every = max(1, PA.ORBIT_STEPS // PA.ORBIT_REC)
    M = torch.zeros(h, h, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([M], lr=PA.ORBIT_LR)
    path = []
    for step in range(PA.ORBIT_STEPS + 1):
        Q = torch.matrix_exp(M - M.T)
        if step % every == 0:
            path.append(read(Q.detach()))
        if step == PA.ORBIT_STEPS:
            break
        v = A.pair(*A.grams(Q @ E_pre, W_post @ Q.T))
        opt.zero_grad()
        (-sign * v).backward()
        opt.step()
    return Q.detach(), path


def network(seed):
    """``(E_pre, W_post, read)`` for one seed's ReLU network: ``read(Q)``
    gives ``(rho, test accuracy)``."""
    d = PA._training(PA.tag(ACT, seed))
    ck = d["checkpoints"][list(d["epochs"]).index(PA.EPOCH)]
    W = [ck[f"layers.{i}.weight"].double() for i in range(3)]
    b = [ck[f"layers.{i}.bias"].double() for i in range(3)]
    X, y = PA._test_set()
    f = PA.FN[ACT]
    h1 = f(X @ W[0].T + b[0])
    W_pre, W_post, b_pre = W[POP], W[POP + 1], b[POP]
    E_pre = torch.cat([W_pre, b_pre[:, None]], dim=1)

    @torch.no_grad()
    def read(Q):
        z = f(h1 @ (Q @ W_pre).T + Q @ b_pre) @ (W_post @ Q.T).T + b[2]
        return (float(A.pair(*A.grams(Q @ E_pre, W_post @ Q.T))),
                float((z.argmax(1) == y).double().mean() * 100))
    return E_pre, W_post, read


def over_seeds():
    """Panel b's four bases on every search seed: the mean and s.d. of rho
    and test accuracy, which the panel prints under its one network.

    Each seed gets its own Haar rotation (``4000 + seed``, as panel b's) and
    its own search each way. Written into ``fig4.json`` as ``over_seeds``
    without touching the one network's readings or matrices, since the search
    is not bit-reproducible. s.d. over seeds with ``ddof=0``, as panel d's
    bands (``orbit.py``).
    """
    seeds = list(PA.ORBIT_SEEDS)
    rows = {name: [] for name in BASES}
    for seed in seeds:
        E_pre, W_post, read = network(seed)
        h = E_pre.shape[0]
        Q_max, _ = searched(E_pre, W_post, +1, read)
        Q_min, _ = searched(E_pre, W_post, -1, read)
        Qs = {"neuron": torch.eye(h, dtype=torch.float64),
              "random": haar_rotation(h, 4000 + seed),
              "max": Q_max, "min": Q_min}
        for name in BASES:
            rows[name].append(read(Qs[name]))
        print(f"  seed {seed}: " + "   ".join(
            f"{n} {rows[n][-1][0]:+.3f} {rows[n][-1][1]:.1f}%" for n in BASES))
    summ = {"seeds": seeds, "ddof": 0}
    for name in BASES:
        r = np.array(rows[name])
        summ[name] = {"rho": r[:, 0].round(4).tolist(),
                      "test_acc": r[:, 1].round(3).tolist(),
                      "rho_mean": float(r[:, 0].mean()),
                      "rho_sd": float(r[:, 0].std()),
                      "acc_mean": float(r[:, 1].mean()),
                      "acc_sd": float(r[:, 1].std())}
    out, _ = json.JSONDecoder().raw_decode(open(OUT).read())
    out["over_seeds"] = summ
    os.remove(OUT)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    for name in BASES:
        v = summ[name]
        print(f"  {name:<7} rho {v['rho_mean']:+.3f} +- {v['rho_sd']:.3f}   "
              f"test {v['acc_mean']:.1f} +- {v['acc_sd']:.1f}%")
    print(f"patched over_seeds in {OUT}")


def main():
    SEED, rms, all_rms = representative_seed()
    print(f"seed {SEED}: r.m.s. distance from the mean accuracy curve "
          f"{rms:.2f} points (all seeds: {all_rms})")
    d = PA._training(PA.tag(ACT, SEED))
    ck = d["checkpoints"][list(d["epochs"]).index(PA.EPOCH)]
    W = [ck[f"layers.{i}.weight"].double() for i in range(3)]
    b = [ck[f"layers.{i}.bias"].double() for i in range(3)]
    X, y = PA._test_set()
    f = PA.FN[ACT]
    h1 = f(X @ W[0].T + b[0])
    W_pre, W_post, b_pre = W[POP], W[POP + 1], b[POP]
    # Every reading on the extended incoming matrix [W | b], rotated with the
    # weights; the forward pass keeps W and b apart.
    E_pre = torch.cat([W_pre, b_pre[:, None]], dim=1)
    h = W_pre.shape[0]

    @torch.no_grad()
    def read(Q):
        """``(rho, test accuracy)`` of the network rewritten by ``Q``."""
        z = f(h1 @ (Q @ W_pre).T + Q @ b_pre) @ (W_post @ Q.T).T + b[2]
        return (float(A.pair(*A.grams(Q @ E_pre, W_post @ Q.T))),
                float((z.argmax(1) == y).double().mean() * 100))

    Q_max, up = searched(E_pre, W_post, +1, read)
    Q_min, down = searched(E_pre, W_post, -1, read)
    Qs = {"neuron": torch.eye(h, dtype=torch.float64),
          "random": haar_rotation(h, 4000 + SEED),
          "max": Q_max, "min": Q_min}

    out = {"run": PA.tag(ACT, SEED), "seed": SEED, "seed_rms": rms,
           "seed_rms_all": all_rms, "epoch": PA.EPOCH, "pop": POP,
           "h": h, "bases": list(BASES), "readings": {}}
    mats = {}
    for name in BASES:
        Q = Qs[name]
        assert torch.allclose(Q @ Q.T, torch.eye(h, dtype=torch.float64),
                              atol=1e-10)
        gi, go = A.grams(Q @ E_pre, W_post @ Q.T)
        z = f(h1 @ (Q @ W_pre).T + Q @ b_pre) @ (W_post @ Q.T).T + b[2]
        gi_n, go_n = gi.numpy(), go.numpy()
        out["readings"][name] = {
            "rho": float(A.pair(gi, go)),
            "ka": float(A.kernel_alignment(gi, go)),
            "test_acc": float((z.argmax(1) == y).double().mean() * 100),
            # The share of each Gram's squared norm on its diagonal: what rho
            # leaves out and KA keeps, and the only thing a conjugation moves
            # between the two readings.
            "diag_in": float((np.diag(gi_n) ** 2).sum() / (gi_n ** 2).sum()),
            "diag_out": float((np.diag(go_n) ** 2).sum() / (go_n ** 2).sum())}
        # Ordered for drawing by G_in's leading eigenvector: a permutation of
        # the units, under which rho and KA are both unchanged.
        lead = np.linalg.eigh(gi_n)[1][:, -1]
        lead = lead * np.sign(lead.sum() or 1.0)
        o = np.argsort(lead)
        mats[f"{name}_G_in"] = gi_n[np.ix_(o, o)].astype(np.float32)
        mats[f"{name}_G_out"] = go_n[np.ix_(o, o)].astype(np.float32)
        #: The basis itself, in float64: the search is not bit-reproducible
        #: across runs (1200 Adam steps amplify rounding differences), so the
        #: four bases are kept rather than left to be searched again.
        mats[f"{name}_Q"] = Q.numpy()

    os.makedirs(OUT_DIR, exist_ok=True)
    # Removed first: the SMB share does not always truncate on "w".
    for p in (OUT, OUT_NPZ):
        if os.path.exists(p):
            os.remove(p)
    np.savez_compressed(OUT_NPZ, **mats)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"run {out['run']}, hidden {POP + 1}, epoch {PA.EPOCH}")
    for name in BASES:
        r = out["readings"][name]
        print(f"  {name:<7} rho {r['rho']:+.3f}   KA {r['ka']:.4f}   "
              f"test {r['test_acc']:5.1f}%   diag share in {r['diag_in']:.3f} "
              f"out {r['diag_out']:.3f}")
    print(f"wrote {OUT}\n      {OUT_NPZ}")


if __name__ == "__main__":
    # ``--seeds`` adds the ten-seed summary only; plain runs redo the one
    # network (and its search) and drop it, so run ``--seeds`` after.
    over_seeds() if "--seeds" in sys.argv else main()
