"""Collect Figure 4d's searched orbit into ``processed/fig4/orbit.json``.

The orbit search (:func:`orbit_all`) is what Figure 4 draws. The same file also
holds the per-epoch readings below, which the Methods quote. The question is
what a nonlinearity has to do before a *neuron-wise* alignment means
anything::

    identity   f(x) = x               GL(h): the score is a gauge choice
    sigmoid    saturating, not odd    permutations
    relu       one-sided, homogeneous permutations and positive rescalings

Three readings per network, all at the same epochs and all over ten seeds:

    usage       the Lorenz curve of ||u_i|| ||v_i|| -- how evenly the layer
                spreads the function over its neurons, at :data:`EPOCH`.
    r, ka       local alignment (the quadratic pair correlation, Figure 2's
                rho) and kernel alignment, per epoch. The pair is the
                point: KA is a global quantity that starts high and barely
                moves, rho is written in the neuron basis and has to be built.
    accuracy    per epoch, so a low alignment can be told from a broken fit.

    python code/simulations/mlp/train_grid.py --grid fig4 --epochs 20 \
        --save-every 1 --seeds 0 1 2 3 4 5 6 7 8 9
    python code/fig4/orbit.py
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
from lib.data import as_arrays, mnist_datasets
from lib.subspace import neuron_usage

OUT = os.path.join(_ROOT, "processed", "fig4", "orbit.json")

#: Drawn in this order, which is the order of the argument: no nonlinearity,
#: then the saturating curve, then the rectifying one.
ACTS = ("identity", "sigmoid", "relu")
SEEDS = tuple(range(10))
EPOCH = 20                   # the clock Figures 2 and 3 use
POP = 1                      # the 128-unit layer, where the readout is 10-d
N_GRID = 41                  # points on the Lorenz curve


#: The hidden layer written in a rotated basis. ``W_pre -> Q W_pre``,
#: ``W_post -> W_post Q^T`` and ``b_pre -> Q b_pre`` conjugates the layer's two
#: Grams by the same orthonormal ``Q``. Through a *linear* activation the ``Q``
#: and ``Q^T`` meet and cancel, so the network computes exactly what it did
#: before; through any coordinate-wise nonlinearity they do not, because the
#: activation is applied between them and does not commute with ``Q``.
#:
#: ``Q = exp(t S)`` with ``S`` antisymmetric and scaled to unit spectral norm,
#: so ``t`` is the largest rotation angle in radians, ``t = 0`` is the identity
#: and ``t = pi`` is as far as a rotation goes. Sampled evenly: what the panel
#: plots along it is the alignment and the accuracy, which move on that scale.
GAUGE_T = tuple(float(v) for v in np.linspace(0.0, np.pi, 16))
#: What each activation does, as a function of the pre-activation.
FN = {"identity": lambda z: z,
      "sigmoid": torch.sigmoid,
      "relu": lambda z: z.clamp(min=0)}


#: The orbit search. A *random* rotation is not the interesting one -- it moves
#: the local alignment by less than 0.01 and the global one not at all, which
#: is Figure 2's randomised test and is already reported there. What this panel
#: needs is how far the orbit *reaches*: gradient ascent and descent on the
#: local alignment itself over ``Q = exp(M - M^T)``, which is orthonormal for
#: any ``M``, recording the global alignment and the test accuracy along the
#: way.
ORBIT_ACTS = ("identity", "relu", "sigmoid")
#: Ten seeds, the same ten the trajectories use: at the low-rho end the seeds'
#: accuracies spread by 11 points (s.d.), too wide for a mean of fewer to say
#: where the curve sits.
ORBIT_SEEDS = tuple(range(10))
ORBIT_STEPS, ORBIT_LR, ORBIT_REC = 1200, 0.02, 30
#: The common grid the seeds' paths are interpolated onto before averaging.
#: Each seed reaches a slightly different extent, so the grid is trimmed to
#: what every seed actually covered -- extrapolating a search result would
#: invent orbit that was never visited.
ORBIT_GRID = 41
#: The other two global readings recorded along the search, beside KA: the
#: commutator J and the top-k subspace overlap S_k at this k,
#: the readout's dimension (G_out has rank 10). All three are unchanged by
#: the conjugation, so their curves are flat; Figure 4d draws them for ReLU.
ORBIT_K = 10


def _test_set():
    """MNIST's test images, flattened, and their labels. Loaded once."""
    if not hasattr(_test_set, "cache"):
        _, test = mnist_datasets()
        X, y = as_arrays(test)
        _test_set.cache = (
            torch.as_tensor(np.asarray(X), dtype=torch.float64)
                 .reshape(len(X), -1),
            torch.as_tensor(np.asarray(y)))
    return _test_set.cache


def identifiability(ck, act, seed):
    """How far the layer's function moves as its hidden basis is rotated.

    Returned as the largest change in the output logits relative to their own
    scale, so it is zero exactly when the rotation costs the function nothing,
    and order 1 when the network has been rewritten. Test accuracy comes with
    it because a reader will want it, but it is the blunter instrument: logits
    move by 14%% before a single prediction flips.

    The permutation control is the other half of the claim. Every activation
    here is coordinate-wise, so relabelling the units is a symmetry of all three
    and has to come back as machine zero for all three -- if it did not, the
    measurement would be picking up something other than the basis.
    """
    X, y = _test_set()
    f = FN[act]
    W = [ck[f"layers.{i}.weight"].double() for i in range(3)]
    b = [ck[f"layers.{i}.bias"].double() for i in range(3)]
    h1 = f(X @ W[0].T + b[0])
    h = W[1].shape[0]
    # What the readings see: the extended incoming matrix [W | b], rotated
    # with the weights (Q E = [Q W | Q b]).
    E = torch.cat([W[1], b[1][:, None]], dim=1)

    def out(Q, Qinv):
        return f(h1 @ (Q @ W[1]).T + Q @ b[1]) @ (W[2] @ Qinv).T + b[2]

    eye = torch.eye(h, dtype=torch.float64)
    z0 = out(eye, eye)
    scale = float(z0.abs().max())
    base = z0.argmax(1)

    g = torch.Generator().manual_seed(4000 + seed)
    S = torch.randn(h, h, generator=g, dtype=torch.float64)
    S = S - S.T                                   # antisymmetric
    S = S / torch.linalg.matrix_norm(S, 2)        # unit spectral norm
    dev, acc, flip, rho, ka = [], [], [], [], []
    for t in GAUGE_T:
        Q = torch.matrix_exp(t * S)
        z = out(Q, Q.T)
        dev.append(float((z - z0).abs().max()) / scale)
        acc.append(float((z.argmax(1) == y).double().mean() * 100))
        flip.append(float((z.argmax(1) != base).double().mean() * 100))
        #: The same rotation read by the two alignments. Both Grams are
        #: conjugated by the same ``Q``, so this part of the sweep does not
        #: depend on the activation at all -- only on where each network's own
        #: Grams start. What depends on the activation is the cost above.
        gi, go = A.grams(Q @ E, W[2] @ Q.T)
        rho.append(float(A.pair(gi, go)))
        ka.append(float(A.kernel_alignment(gi, go)))

    P = torch.zeros(h, h, dtype=torch.float64)
    P[torch.arange(h), torch.randperm(h, generator=g)] = 1.0
    zp = out(P, P.T)
    return {"dev": dev, "acc": acc, "flip": flip,
            "rot_rho": rho, "rot_ka": ka,
            "acc0": float((base == y).double().mean() * 100),
            "perm_dev": float((zp - z0).abs().max()) / scale}


def orbit(ck, act):
    """Drive the local alignment along the orbit; watch the other two readings.

    ``W_pre -> Q W_pre``, ``W_post -> W_post Q^T`` with ``Q`` orthonormal. For a
    linear activation every point on this path is the same function written in
    a different basis; for a nonlinear one it is a different network, and the
    accuracy column is what says which.
    """
    X, y = _test_set()
    f = FN[act]
    W = [ck[f"layers.{i}.weight"].double() for i in range(3)]
    b = [ck[f"layers.{i}.bias"].double() for i in range(3)]
    h1 = f(X @ W[0].T + b[0])
    h = W[1].shape[0]
    # What the readings see: the extended incoming matrix [W | b], rotated
    # with the weights (Q E = [Q W | Q b]).
    E = torch.cat([W[1], b[1][:, None]], dim=1)

    @torch.no_grad()
    def read(Q):
        gi, go = A.grams(Q @ E, W[2] @ Q.T)
        z = f(h1 @ (Q @ W[1]).T + Q @ b[1]) @ (W[2] @ Q.T).T + b[2]
        return (float(A.pair(gi, go)), float(A.kernel_alignment(gi, go)),
                float((z.argmax(1) == y).double().mean() * 100),
                float(A.commutator(gi, go)),
                float(A.subspace_overlap(gi, go, ORBIT_K)))

    #: The untouched network: Q = I, which is where both walks start. Read
    #: once and returned separately, so the dot the figure draws is this
    #: network at this epoch rather than a point interpolated off the averaged
    #: path -- and so it is averaged over ORBIT_SEEDS, the seeds the search was
    #: actually run on.
    own = read(torch.eye(h, dtype=torch.float64))
    pts, every = [], max(1, ORBIT_STEPS // ORBIT_REC)
    for sign in (+1, -1):
        M = torch.zeros(h, h, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([M], lr=ORBIT_LR)
        for step in range(ORBIT_STEPS + 1):
            Q = torch.matrix_exp(M - M.T)          # orthonormal for any M
            gi, go = A.grams(Q @ E, W[2] @ Q.T)
            v = A.pair(gi, go)
            if step % every == 0:
                pts.append(read(Q.detach()))
            opt.zero_grad()
            (-sign * v).backward()
            opt.step()
    pts.sort()
    return pts, own


def orbit_all(acts=ORBIT_ACTS):
    """Every activation's orbit, averaged over seeds on a common rho grid."""
    paths = {}
    for act in acts:
        per_seed, owns = [], []
        for seed in ORBIT_SEEDS:
            d = _training(tag(act, seed))
            i = list(d["epochs"]).index(EPOCH)
            path, own = orbit(d["checkpoints"][i], act)
            per_seed.append(path)
            owns.append(own)
        lo = max(min(p[0] for p in ps) for ps in per_seed)
        hi = min(max(p[0] for p in ps) for ps in per_seed)
        grid = np.linspace(lo, hi, ORBIT_GRID)
        ka = np.array([np.interp(grid, [p[0] for p in ps], [p[1] for p in ps])
                       for ps in per_seed])
        ac = np.array([np.interp(grid, [p[0] for p in ps], [p[2] for p in ps])
                       for ps in per_seed])
        jj = np.array([np.interp(grid, [p[0] for p in ps], [p[3] for p in ps])
                       for ps in per_seed])
        sk = np.array([np.interp(grid, [p[0] for p in ps], [p[4] for p in ps])
                       for ps in per_seed])
        paths[act] = {"seeds": list(ORBIT_SEEDS),
                      # Every seed's own curve on the common grid, and its
                      # reading at Q = I, so a single seed can be drawn
                      # against the mean (Figure 4b picks the
                      # seed nearest it).
                      "acc_seed": ac.round(3).tolist(),
                      "ka_seed": ka.round(4).tolist(),
                      "own_seed": [[round(float(v), 4) for v in o] for o in owns],
                      "reach_seed": [[float(min(p[0] for p in ps)),
                                      float(max(p[0] for p in ps))]
                                     for ps in per_seed],
                      "own_rho": float(np.mean([o[0] for o in owns])),
                      "own_ka": float(np.mean([o[1] for o in owns])),
                      "own_acc": float(np.mean([o[2] for o in owns])),
                      "own_comm": float(np.mean([o[3] for o in owns])),
                      "own_s_k": float(np.mean([o[4] for o in owns])),
                      "k": ORBIT_K,
                      "own_rho_sd": float(np.std([o[0] for o in owns])),
                      "rho": grid.round(4).tolist(),
                      "ka": ka.mean(0).round(4).tolist(),
                      "ka_sd": ka.std(0).round(4).tolist(),
                      "acc": ac.mean(0).round(3).tolist(),
                      "acc_sd": ac.std(0).round(3).tolist(),
                      "comm": jj.mean(0).round(4).tolist(),
                      "comm_sd": jj.std(0).round(4).tolist(),
                      "s_k": sk.mean(0).round(4).tolist(),
                      "s_k_sd": sk.std(0).round(4).tolist(),
                      "reach": [float(lo), float(hi)],
                      "n_seeds": len(ORBIT_SEEDS)}
    return paths


def tag(act, seed):
    return f"512_128-{act}-origin-rnd-s{seed}-e{EPOCH}"


def _training(t):
    path = os.path.join(_ROOT, "runs", "mlp", t, "training.pth")
    if not os.path.exists(path):
        sys.exit(f"missing run {t}\n  python code/simulations/mlp/train_grid.py "
                 f"--grid fig4 --epochs {EPOCH} --save-every 1 "
                 f"--seeds {' '.join(str(s) for s in SEEDS)}")
    return torch.load(path, weights_only=False)


def _weights(ck):
    """``(W~_pre, W_post)``: the extended incoming matrix ``[W | b]``
    (``lib.alignment.extended``) and the outgoing one."""
    return (A.incoming(ck, POP).numpy(),
            ck[f"layers.{POP + 1}.weight"].double().numpy())


def mass(G_in, G_out):
    """How the two Grams' Frobenius mass splits between diagonal and off.

    Everything KA is made of. For two
    lists of n numbers ``<p,q> = n (mean_p mean_q + sd_p sd_q corr(p,q))``, so
    splitting the entries of each Gram into the h diagonal ones and the
    h(h-1) off-diagonal ones turns the Frobenius inner product into

        KA = c0 + c1 rho_1' + c2 rho_2

    with ``rho_1'`` the correlation of the diagonals and ``rho_2`` that of the
    off-diagonals. ``diag_in``/``diag_out`` are each Gram's own share of its
    squared norm carried by its diagonal -- the quantity that decides whether
    KA has any room to be about anything other than ``rho_2``.
    """
    X = np.asarray(G_in, dtype=float)
    Y = np.asarray(G_out, dtype=float)
    n = X.shape[0]
    iu = np.triu_indices(n, 1)
    nD, nO = n, n * (n - 1)
    dX, dY, oX, oY = np.diag(X), np.diag(Y), X[iu], Y[iu]
    nX, nY = np.linalg.norm(X), np.linalg.norm(Y)
    mDX, sDX, mDY, sDY = dX.mean(), dX.std(), dY.mean(), dY.std()
    mOX, sOX, mOY, sOY = oX.mean(), oX.std(), oY.mean(), oY.std()
    out = {"diag_in": nD * (mDX ** 2 + sDX ** 2) / nX ** 2,
           "diag_out": nD * (mDY ** 2 + sDY ** 2) / nY ** 2,
           "c0": (nD * mDX * mDY + nO * mOX * mOY) / (nX * nY),
           "c1": nD * sDX * sDY / (nX * nY),
           "c2": nO * sOX * sOY / (nX * nY)}
    #: The two mass weights of the Cauchy-Schwarz split, w_D + w_O <= 1.
    out["w_diag"] = float(np.sqrt(out["diag_in"] * out["diag_out"]))
    out["w_off"] = float(np.sqrt((1 - out["diag_in"]) * (1 - out["diag_out"])))
    return {k: float(v) for k, v in out.items()}


MASS_KEYS = ("diag_in", "diag_out", "c0", "c1", "c2", "w_diag", "w_off")


def _stat(rows, nd=4):
    """Mean and s.d. over seeds of a list of equal-length curves.

    ``nd=None`` keeps full precision. Rounding is a kindness to anyone reading
    the JSON, but it is destructive for a quantity that spans many orders of
    magnitude: the linear network's output deviation under a rotation is about
    1e-15, and six decimal places store that as an exact zero -- which is the
    right answer for the wrong reason, and indistinguishable from a bug.
    """
    a = np.asarray(rows, dtype=float)
    if nd is None:
        return a.mean(0).tolist(), a.std(0).tolist()
    return a.mean(0).round(nd).tolist(), a.std(0).round(nd).tolist()


def one(act):
    """Every curve this panel draws for one activation, over the seeds."""
    r, ka, tr, te, lorenz, prs = [], [], [], [], [], []
    massed, ident = {}, []
    epochs = None
    for seed in SEEDS:
        d = _training(tag(act, seed))
        eps = list(d["epochs"])
        if epochs is None:
            epochs = eps
        elif eps != epochs:
            sys.exit(f"{tag(act, seed)} has epochs {eps[:5]}..., "
                     f"expected {epochs[:5]}...")
        rr, kk, mm = [], [], {k: [] for k in MASS_KEYS}
        for ck in d["checkpoints"]:
            W_pre, W_post = _weights(ck)
            # The quadratic form on both sides, which is what Figures 2 and 3
            # report; the cosine form is a different reading, not a rescaling.
            G_in, G_out = A.grams(W_pre, W_post)
            rr.append(float(A.pair(G_in, G_out)))
            kk.append(float(A.kernel_alignment(G_in, G_out)))
            row = mass(G_in, G_out)
            #: The affine form has to close, at every epoch of every seed --
            #: it is an identity, so a failure here is a bug and not a result.
            assert abs(row["c0"] + row["c1"] * float(A._corr(
                torch.diagonal(A.as_t(G_in)), torch.diagonal(A.as_t(G_out))))
                + row["c2"] * rr[-1] - kk[-1]) < 1e-9
            for k in MASS_KEYS:
                mm[k].append(row[k])
        r.append(rr)
        ka.append(kk)
        for k in MASS_KEYS:
            massed.setdefault(k, []).append(mm[k])
        tr.append(d["train_acc"])
        te.append(d["test_acc"])
        # The usage curve and the rotation sweep are snapshots, at the epoch
        # the figure is read.
        ident.append(identifiability(d["checkpoints"][eps.index(EPOCH)],
                                     act, seed))
        u = neuron_usage(*_weights(d["checkpoints"][eps.index(EPOCH)]))
        v = np.sort(u["usage"])[::-1]
        cum = np.concatenate([[0.0], np.cumsum(v) / v.sum()])
        lorenz.append(np.interp(np.linspace(0.0, 1.0, N_GRID),
                                np.arange(len(cum)) / (len(cum) - 1), cum))
        prs.append(u["usage_pr_frac"])

    #: The accuracy curve is stored as ``test_acc_traj`` with its spread under
    #: ``test_acc_sd``, not ``test_acc_traj_sd``: ``test_acc`` is the single
    #: end-of-training number below, and the two would then differ by a suffix
    #: that means "trajectory" in one name and nothing in the other.
    out = {"n_seeds": len(SEEDS)}
    for key, sd_key, rows, nd in (("r", "r_sd", r, 4), ("ka", "ka_sd", ka, 4),
                                  ("train_acc", "train_acc_sd", tr, 3),
                                  ("test_acc_traj", "test_acc_sd", te, 3)):
        out[key], out[sd_key] = _stat(rows, nd)
    for k in MASS_KEYS:
        out[k], out[k + "_sd"] = _stat(massed[k], 4)
    out["train_acc_end"] = out["train_acc"][-1]
    out["test_acc"] = out["test_acc_traj"][-1]
    out["dev"], out["dev_sd"] = _stat([i["dev"] for i in ident], None)
    for k in ("acc", "flip", "rot_rho", "rot_ka"):
        out[k], out[k + "_sd"] = _stat([i[k] for i in ident], 4)
    for k in ("acc0", "perm_dev"):
        out[k] = float(np.mean([i[k] for i in ident]))
        out[k + "_max"] = float(np.max([i[k] for i in ident]))
    cum, cum_sd = _stat(lorenz)
    usage = {"x": np.linspace(0.0, 1.0, N_GRID).round(4).tolist(),
             "cum": cum, "cum_sd": cum_sd, "n_seeds": len(SEEDS),
             "usage_pr_frac": float(np.mean(prs)),
             "usage_pr_frac_sd": float(np.std(prs))}
    return epochs, out, usage


def _write(out):
    """Write ``orbit.json``, removing the old file first: on the project's SMB
    share an ``open(..., "w")`` does not always truncate, and a shorter file
    then keeps the tail of the longer one after its closing brace."""
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT):
        os.remove(OUT)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)


def main():
    out = {"epoch": EPOCH, "pop": POP, "seeds": list(SEEDS),
           "acts": list(ACTS), "gauge_t": list(GAUGE_T),
           "orbit_acts": list(ORBIT_ACTS), "orbit_seeds": list(ORBIT_SEEDS),
           "activation": {}, "usage": {}}
    epochs = None
    for act in ACTS:
        eps, out["activation"][act], out["usage"][act] = one(act)
        epochs = eps if epochs is None else epochs
    out["epochs"] = epochs
    out["acc_epochs"] = epochs
    print(f"searching the orbit: {len(ORBIT_ACTS)} activations x "
          f"{len(ORBIT_SEEDS)} seeds x 2 directions x {ORBIT_STEPS} steps ...")
    out["orbit"] = orbit_all()

    _write(out)

    w = max(len(a) for a in ACTS) + 2
    print(f"{'activation':<{w}}{'PR_use/h':>9}{'rho(0)':>9}{'rho(%d)' % EPOCH:>9}"
          f"{'KA(0)':>8}{'KA(%d)' % EPOCH:>9}{'train':>8}{'test':>8}")
    for act in ACTS:
        v, u = out["activation"][act], out["usage"][act]
        print(f"{act:<{w}}{u['usage_pr_frac']:>9.3f}"
              f"{v['r'][0]:>+9.3f}{v['r'][-1]:>+9.3f}"
              f"{v['ka'][0]:>+8.3f}{v['ka'][-1]:>+9.3f}"
              f"{v['train_acc_end']:>7.1f}%{v['test_acc']:>7.1f}%")

    print("\nmass split: the diagonal's share of each Gram's squared norm, and"
          "\nthe three coefficients of KA = c0 + c1 rho_1' + c2 rho_2")
    print(f"{'activation':<{w}}{'epoch':>6}{'diag G_in':>11}{'diag G_out':>12}"
          f"{'c0':>8}{'c1':>7}{'c2':>7}")
    for act in ACTS:
        v = out["activation"][act]
        for e in (0, 1, 2, 5, 10, EPOCH):
            i = epochs.index(e)
            print(f"{act if e == 0 else '':<{w}}{e:>6}{v['diag_in'][i]:>11.3f}"
                  f"{v['diag_out'][i]:>12.3f}{v['c0'][i]:>8.3f}"
                  f"{v['c1'][i]:>7.3f}{v['c2'][i]:>7.3f}")
    print("\nis the neuron basis identifiable? the layer's output under an"
          "\northonormal change of hidden basis, relative to its own scale")
    ti = [min(range(len(GAUGE_T)), key=lambda j: abs(GAUGE_T[j] - v))
          for v in (0.0, np.pi / 4, np.pi / 2, np.pi)]
    print(f"{'activation':<{w}}{'reading':<10}" +
          "".join(f"{lab:>11}" for lab in ("t=0", "t=pi/4", "t=pi/2", "t=pi")))
    for act in ACTS:
        v = out["activation"][act]
        for k, lab, fmt in (("rot_rho", "local rho", "%+11.3f"),
                            ("rot_ka", "global KA", "%+11.3f"),
                            ("acc", "test acc", "%10.1f%%"),
                            ("dev", "output", "%11.1e")):
            print(f"{act if k == 'rot_rho' else '':<{w}}{lab:<10}"
                  + "".join(fmt % v[k][j] for j in ti))
    print("\nwhat a SEARCHED rotation reaches, and what it costs")
    print(f"{'activation':<{w}}{'rho reaches':>22}{'KA over that range':>22}"
          f"{'test acc over it':>20}")
    for act in ORBIT_ACTS:
        o = out["orbit"][act]
        ka, ac = np.array(o["ka"]), np.array(o["acc"])
        print(f"{act:<{w}}{'%+.3f .. %+.3f' % tuple(o['reach']):>22}"
              f"{'%+.3f .. %+.3f' % (ka.min(), ka.max()):>22}"
              f"{'%.1f%% .. %.1f%%' % (ac.min(), ac.max()):>20}")
    print(f"\n  the untouched network at epoch {EPOCH}, over the "
          f"{len(ORBIT_SEEDS)} seeds the search ran on:")
    print(f"  {'activation':<{w}}{'rho':>10}{'KA':>9}{'test acc':>11}"
          f"{'rho, 10 seeds':>16}")
    for act in ORBIT_ACTS:
        o = out["orbit"][act]
        print(f"  {act:<{w}}{o['own_rho']:>+10.3f}{o['own_ka']:>+9.3f}"
              f"{o['own_acc']:>10.1f}%{out['activation'][act]['r'][-1]:>+16.3f}")

    print(f"\n{'activation':<{w}}{'a relabelling moves the output by':<36}")
    for act in ACTS:
        print(f"{act:<{w}}{out['activation'][act]['perm_dev_max']:.1e}")
    print("  (a relabelling is a symmetry of every coordinate-wise activation,"
          "\n   so that last column has to be machine zero for all three)")

    h = 128
    print(f"\nat epoch 0 the split is architecture, not training:"
          f"\n  G_in   d/(d+h-1) = 512/{512+h-1} = {512/(512+h-1):.3f}"
          f"\n  G_out  k/(k+h-1) =  10/{10+h-1} = {10/(10+h-1):.3f}")
    print(f"\n{len(ACTS)} activations x {len(SEEDS)} seeds x "
          f"{len(epochs)} epochs\nwrote {OUT}")


if __name__ == "__main__":
    main()
