"""Second-order alignment at init in deep networks, depth by depth: the runs
of Figure 6 (``figure.py``).

Depths ``L`` = 2-5 hidden layers, widths falling linearly from 512 to 64.
Arms::

    aligned    every hidden population has
               ``G_in = diag(||u_i||^2) + c off(G_out)`` (:func:`align`):
               rho = 1, every incoming norm the default draw's
    scrambled  the aligned network with every hidden layer's rows, bias
               included, permuted (:func:`scramble`); nothing is redrawn
    matched    scrambled, layer k times its own gain g_k (weights and bias) so
               that every layer's RMS output, hidden layers and logits, equals
               the aligned network's at init (:func:`match`), on the first
               2000 MNIST training images; calibrated per seed

The control is exact. Row permutations leave every weight matrix's singular
values, ``U^T U`` and entries, every neuron's incoming and outgoing norm, the
diagonals of both Grams, the off-diagonal entries of ``G_in`` as a set, and
every ``G_out`` unchanged; only which neuron's inputs go with which neuron's
outputs differs (``rho ~ 0``). Activity, gradients and the network's function
differ, which is the effect under study. ``aligned - scrambled`` is the
alignment of the connectivity, everything else in it held. ``matched`` gives
that up on purpose: its spectra are rescaled so that the forward activity is
the aligned network's, layer by layer; ``aligned - matched`` is what is left of
the alignment once activity is matched. In figures: aligned, permuted, and
permuted, activity-matched.

Per depth, everything is ``protocol.py``'s: MNIST (60k), 5e5 plain SGD steps (lr 1e-3, batch 256; converged: MNIST reaches 100%
training accuracy from 4 hidden), seeds 0-9 (``ALL_SEEDS``); zero-shot MNIST
shifts and USPS (the pretrained network, its MNIST readout included, read on
the USPS test set with no training); then a linear probe on the whole of USPS
and FashionMNIST from the pretrained network. No fine-tuning: the probe
reads what the pretrained features generalise to.

    python code/fig6/deep.py                      # everything, in turn
    python code/fig6/deep.py --depths 2 3 --seeds 0
    python code/fig6/deep.py --list               # one job per line ...
    python code/fig6/deep.py --job 5 aligned 0 --device cpu --threads 1
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from lib.config import PROCESSED_ROOT, default_device                 # noqa: E402
from lib.models import MLP                                          # noqa: E402
from fig6 import protocol as S                                # noqa: E402

RUNS = os.path.join(PROCESSED_ROOT, "fig6", "runs")
STEPS = 500_000
#: Figure 6 runs ten seeds.
ALL_SEEDS = tuple(range(10))
DEPTHS = (2, 3, 4, 5)
ARMS = ("aligned", "scrambled", "matched")
CALIB_N = 2000                 # the matched arm's calibration batch
#: :func:`align` caps ``c`` at this fraction of the largest value that keeps
#: its target positive definite, where the spread's ``c`` would not.
C_MARGIN = 0.95


def widths(depth):
    return tuple(int(round(w)) for w in np.linspace(512, 64, depth))


# -------------------------------------------------------------- the arms
def _haar_rows(h, d, g):
    """``h`` orthonormal rows in ``R^d`` (``h <= d``), uniformly random."""
    Q, R = torch.linalg.qr(torch.randn(d, h, generator=g, dtype=torch.float64))
    return (Q * torch.sign(torch.diagonal(R))).T


@torch.no_grad()
def align(model, seed):
    """Every hidden population at ``G_in = diag(||u_i||^2) + c off(G_out)``:
    rho = 1, the first order left as drawn.

    The diagonal is each neuron's own ``||u_i||^2`` in the plain init (bias
    included), so every incoming norm, and with it the first order (``r``, the
    correlation of ``||u_i||`` with ``||v_i||``) and the layer's Frobenius
    norm, is plain's. ``c`` is the ratio of the off-diagonal spreads of the
    plain ``U U^T`` and of ``G_out``, capped (``C_MARGIN``) where it would
    leave the target indefinite (never at these widths). The incoming matrix
    becomes ``U = L Q``, ``L L^T`` the target and ``Q`` uniformly random
    orthonormal rows. Populations go from the output end backwards, since a
    population's incoming matrix is the previous one's outgoing.
    """
    g = torch.Generator().manual_seed(seed + 5151)
    layers = model.layers
    for k in reversed(range(len(layers) - 1)):
        W, b = layers[k].weight, layers[k].bias
        U = torch.cat([W, b[:, None]], 1).double()
        G = layers[k + 1].weight.double().T @ layers[k + 1].weight.double()
        eye = torch.eye(len(G), dtype=torch.bool)
        off = G.masked_fill(eye, 0)
        u2 = torch.diag(U.pow(2).sum(1))           # each neuron's own norm, kept
        c = (U @ U.T)[~eye].std() / G[~eye].std()
        if torch.linalg.eigvalsh(u2 + c * off)[0] <= 0:
            # Weyl: min ||u_i||^2 + c lambda_min(off) > 0 is enough.
            c = C_MARGIN * u2.diagonal().min() / -torch.linalg.eigvalsh(off)[0]
        L = torch.linalg.cholesky(u2 + c * off)
        U = L @ _haar_rows(*U.shape, g)
        W.copy_(U[:, :-1])
        b.copy_(U[:, -1])
    return model


@torch.no_grad()
def scramble(model, seed):
    """Permute every hidden layer's rows and biases, each by its own draw."""
    g = torch.Generator().manual_seed(seed + 6161)
    for layer in model.layers[:-1]:
        P = torch.randperm(layer.out_features, generator=g)
        layer.weight.copy_(layer.weight[P])
        layer.bias.copy_(layer.bias[P])
    return model


_CALIB = []


def calib_batch():
    """The first ``CALIB_N`` MNIST training images, normalised."""
    if not _CALIB:
        X, _ = S._mnist_like("mnist", True)
        _CALIB.append(S.normalize(X[:CALIB_N]))
    return _CALIB[0]


def _rms(t):
    return t.pow(2).mean().sqrt().item()


@torch.no_grad()
def layer_rms(model, X):
    """RMS output of every layer: the hidden layers (after the ReLU), then the
    logits."""
    out, h = [], X
    for k, layer in enumerate(model.layers):
        h = layer(h)
        if k < len(model.layers) - 1:
            h = torch.relu(h)
        out.append(_rms(h))
    return out


@torch.no_grad()
def match(model, targets, X):
    """Layer ``k`` (weights and bias) times ``g_k`` so that its RMS output is
    ``targets[k]``, from the input up; exact, since ReLU commutes with a
    positive scale. Returns the gains."""
    gains, h = [], X
    for k, layer in enumerate(model.layers):
        z = layer(h)
        out = torch.relu(z) if k < len(model.layers) - 1 else z
        g = targets[k] / _rms(out)
        layer.weight.mul_(g)
        layer.bias.mul_(g)
        gains.append(g)
        h = out * g
    return gains


def init(arm, seed, hidden):
    torch.manual_seed(seed)
    model = align(MLP(S.D_IN, hidden, S.D_OUT, "relu"), seed)
    if arm == "aligned":
        return model
    targets = layer_rms(model, calib_batch()) if arm == "matched" else None
    model = scramble(model, seed)
    if arm == "matched":
        match(model, targets, calib_batch())
    return model


def first_order(model):
    """Per hidden population: the layer's norm ratio and the mean per-neuron
    imbalance ``|log(||u_i|| / ||v_i||)|`` (0 when balanced)."""
    out = {}
    for k in range(len(model.layers) - 1):
        W, b = model.layers[k].weight, model.layers[k].bias
        u = torch.cat([W, b[:, None]], 1).norm(dim=1).detach()
        v = model.layers[k + 1].weight.norm(dim=0).detach()
        out[f"imbalance_pop{k}"] = float((u / v).log().abs().mean())
        out[f"layer_ratio_pop{k}"] = float(u.pow(2).sum() / v.pow(2).sum())
    return out


# -------------------------------------------------------------------- run
def run_one(depth, arm, seed, data, device):
    hidden = widths(depth)
    model = init(arm, seed, hidden)
    rec = {"depth": depth, "hidden": list(hidden), "arm": arm,
           "seed": seed, "steps": STEPS,
           "init": {**first_order(model), **S.weight_alignment(model)}}
    model = model.to(device)
    t0 = time.time()
    X, y, Xte, yte = data["mnist"]
    rec["n_train"] = len(y)
    rec["train"] = S.pretrain(model, X, y, Xte, yte, STEPS, seed)
    rec["final"] = first_order(model)
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    zs = {"mnist": S.evaluate(model, Xte, yte)[0]}
    zs |= {k: S.evaluate(model, Xs, yte)[0] for k, Xs in S.shifted(Xte, seed).items()}
    zs["usps"] = S.evaluate(model, *data["usps"][2:])[0]
    rec["zeroshot"] = zs
    rec["further"] = S.further_training(sd, seed, data, device, hidden)
    rec["elapsed"] = time.time() - t0
    return rec


def run_path(depth, arm, seed):
    return os.path.join(RUNS, f"L{depth}", f"{arm}-s{seed}.json")


def jobs(depths, arms, seeds):
    """``(depth, arm, seed)`` for every run; deepest first, so that a pool of
    workers finishes together."""
    return [(d, a, s) for d in sorted(depths, reverse=True) for s in seeds
            for a in arms]


def run_job(job, data, device):
    depth, arm, seed = job
    rec = run_one(depth, arm, seed, data, device)
    S.save(run_path(*job), rec)
    tr, zs, ft = rec["train"], rec["zeroshot"], rec["further"]
    print(f"  s{seed} L{depth} {arm:9s} "
          f"| train {tr['train_acc_full']:6.2f} test {tr['test_acc'][-1]:6.2f} "
          f"| rho0 {tr['rho_pop0'][0]:+.2f}->{tr['rho_pop0'][-1]:+.2f} "
          f"| usps0 {zs['usps']:5.2f} | probe "
          + " ".join(f"{t} {ft[t]['probe']:5.2f}" for t in S.TARGETS) + " "
          f"| {rec['elapsed']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depths", type=int, nargs="+", default=list(DEPTHS))
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(ALL_SEEDS))
    ap.add_argument("--list", action="store_true",
                    help="print the jobs still to run, one per line, and exit")
    ap.add_argument("--job", nargs=3, metavar=("DEPTH", "ARM", "SEED"),
                    help="run one job")
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=None,
                    help="torch CPU threads; 1 is fastest per worker at these widths")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    todo = jobs(args.depths, args.arms, args.seeds)
    if args.job:
        d, a, s = args.job
        todo = [(int(d), a, int(s))]
    if not args.force:
        todo = [j for j in todo if not os.path.exists(run_path(*j))]
    if args.list:
        print("\n".join(" ".join(map(str, j)) for j in todo))
        return
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device) if args.device else default_device()
    data = S.load_data(device)
    print(f"device: {device}, steps {STEPS}, {len(todo)} jobs", flush=True)
    for job in todo:
        run_job(job, data, device)


if __name__ == "__main__":
    main()
