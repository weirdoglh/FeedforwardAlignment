"""The training and reading protocol ``deep.py`` runs every network through.

Every optimisation -- pretraining and probe -- is plain SGD, no momentum, lr
1e-3, batch 256: the setting of Alexos, Domingo & Baldi (AAAI 2025). Plain SGD
is not invariant to a neuron's rescaling, which Adam largely is, and that is
where an initialisation's geometry can act. Inputs are normalised to [-1, 1].

Pretraining is on the 60k MNIST training set, true labels. Learning is read at log-spaced steps: accuracy and loss on the training set
(its first 10k samples when larger) and on the MNIST test set, and the
weights' first- and second-order alignment for every hidden population
(extended incoming matrix).

Generalisation to new data
--------------------------
1. Without further training: MNIST test (in distribution), MNIST test rotated,
   translated and noisy, and USPS test (a different digit set, 16 x 16 resized
   to 20 x 20 and padded to 28 x 28, which is how MNIST frames its digits).
2. A linear probe on USPS (same digits) and FashionMNIST (a new label set):
   the body frozen, a fresh linear readout trained on the whole target
   training set.
"""

from __future__ import annotations

import json
import math
import os
import sys

import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from lib import alignment as A
from lib.config import DATA_ROOT
from lib.models import MLP

D_IN, D_OUT = 784, 10
#: Every optimisation -- pretraining and probe -- is plain SGD, no momentum, at
#: Alexos, Domingo & Baldi's (AAAI 2025) setting.
LR, BATCH = 1e-3, 256
TARGETS = ("usps", "fashion")
PROBE_EPOCHS = 50
TRAIN_READ = 10000              # training-set reads use at most this many samples


# ------------------------------------------------------------------- data
def _mnist_like(name, train):
    from torchvision import datasets
    cls = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST}[name]
    ds = cls(DATA_ROOT, train=train, download=True)
    return ds.data.float().div(255).reshape(-1, D_IN), ds.targets.long()


def _usps(train):
    from torchvision import datasets
    ds = datasets.USPS(os.path.join(DATA_ROOT, "USPS"), train=train, download=True)
    x = torch.as_tensor(ds.data, dtype=torch.float32).div(255)[:, None]
    # MNIST's digits sit in a 20 x 20 box centred in 28 x 28; USPS's fill
    # their 16 x 16 frame. Resize to 20 and pad to put them in the same place.
    x = F.pad(F.interpolate(x, size=20, mode="bilinear", align_corners=False), (4,) * 4)
    return x.clamp(0, 1).reshape(-1, D_IN), torch.as_tensor(ds.targets).long()


def normalize(x):
    """Pixels in [0, 1] to [-1, 1]: Alexos, Domingo & Baldi's
    ``Normalize((0.5,), (0.5,))``. Plain SGD is sensitive to the input's mean,
    so it is kept."""
    return 2 * x - 1


def load_data(device):
    """``{name: (X_train, y_train, X_test, y_test)}`` on ``device``, normalised."""
    data = {}
    for name in ("mnist", "fashion"):
        data[name] = (*_mnist_like(name, True), *_mnist_like(name, False))
    data["usps"] = (*_usps(True), *_usps(False))
    return {k: (normalize(Xa).to(device), ya.to(device), normalize(Xb).to(device),
                yb.to(device)) for k, (Xa, ya, Xb, yb) in data.items()}


def shifted(X, seed):
    """MNIST test images under shifts that keep the label.

    ``X`` is normalised; the shifts act on raw pixels, so that what a rotation
    brings in at the border is background, and the result is normalised again.
    """
    g = torch.Generator().manual_seed(seed + 777)
    img = ((X + 1) / 2).reshape(-1, 1, 28, 28)

    def rotate(deg):
        t = math.radians(deg)
        theta = torch.tensor([[math.cos(t), -math.sin(t), 0],
                              [math.sin(t), math.cos(t), 0]],
                             dtype=img.dtype, device=img.device)
        grid = F.affine_grid(theta.expand(len(img), 2, 3), img.shape,
                             align_corners=False)
        return F.grid_sample(img, grid, align_corners=False)

    def shift(px):
        # Diagonal shift; MNIST's 4-pixel empty border means a roll of up to
        # four is a shift, not a wrap.
        return torch.roll(img, shifts=(px, px), dims=(2, 3))

    def noise(s):
        z = torch.randn(img.shape, generator=g).to(img.device)
        return (img + s * z).clamp(0, 1)

    out = {f"rot{d}": rotate(d) for d in (15, 30, 45)}
    out |= {f"shift{p}": shift(p) for p in (2, 4)}
    out |= {f"noise{s}": noise(s) for s in (0.3, 0.6)}
    return {k: normalize(v.reshape(-1, D_IN)) for k, v in out.items()}


# ---------------------------------------------------------------- network
def build(seed, device, hidden):
    """The PyTorch default init at ``seed``, the shell every state is loaded into."""
    torch.manual_seed(seed)
    return MLP(D_IN, hidden, D_OUT, "relu").to(device)


def sgd(params):
    return torch.optim.SGD(params, lr=LR)


def step(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(model(x), y).backward()
    opt.step()


@torch.no_grad()
def evaluate(model, X, y, chunk=10000):
    model.eval()
    correct, loss = 0, 0.0
    for i in range(0, len(y), chunk):
        out = model(X[i:i + chunk])
        loss += F.cross_entropy(out, y[i:i + chunk], reduction="sum").item()
        correct += (out.argmax(1) == y[i:i + chunk]).sum().item()
    model.train()
    return 100.0 * correct / len(y), loss / len(y)


def weight_alignment(model):
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    out = {}
    for pop in range(len(model.layers) - 1):
        G_in, G_out = A.grams(A.incoming(sd, pop), sd[f"layers.{pop + 1}.weight"])
        out[f"rho_pop{pop}"] = float(A.pair(G_in, G_out))
    return out


@torch.no_grad()
def features(model, X):
    model.eval()
    h = X
    for layer in model.layers[:-1]:
        h = F.relu(layer(h))
    model.train()
    return h


# --------------------------------------------------------------- training
def read_steps(total):
    """0, 25, then a factor of sqrt(2) apart, and the last step."""
    s, k = {0, total}, 0
    while (v := round(25 * 2 ** (k / 2))) < total:
        s.add(v)
        k += 1
    return sorted(s)


def pretrain(model, X, y, Xte, yte, steps, seed):
    """``steps`` SGD steps, the data reshuffled at every pass through it."""
    reads = read_steps(steps)
    Xr, yr = X[:TRAIN_READ], y[:TRAIN_READ]
    opt = sgd(model.parameters())
    g = torch.Generator().manual_seed(seed)
    hist = {k: [] for k in ("step", "train_acc", "train_loss", "test_acc", "test_loss")}

    def read(n):
        vals = (n, *evaluate(model, Xr, yr), *evaluate(model, Xte, yte))
        for k, v in zip(("step", "train_acc", "train_loss", "test_acc", "test_loss"), vals):
            hist[k].append(v)
        for k, v in weight_alignment(model).items():
            hist.setdefault(k, []).append(v)

    n = 0
    while n < steps:
        perm = torch.randperm(len(y), generator=g).to(y.device)
        for i in range(0, len(y), BATCH):
            if n in reads:
                read(n)
            idx = perm[i:i + BATCH]
            step(model, opt, X[idx], y[idx])
            n += 1
            if n == steps:
                break
    read(n)
    hist["train_acc_full"], hist["train_loss_full"] = evaluate(model, X, y)
    return hist


def probe(model, data_t, seed):
    """Frozen body, a fresh linear readout trained on the whole target training set."""
    Xtr, ytr, Xte, yte = data_t
    Ftr, Fte = features(model, Xtr), features(model, Xte)
    torch.manual_seed(seed + 11)
    head = torch.nn.Linear(Ftr.shape[1], D_OUT).to(Ftr.device)
    opt = sgd(head.parameters())
    g = torch.Generator().manual_seed(seed + 12)
    for _ in range(PROBE_EPOCHS):
        perm = torch.randperm(len(ytr), generator=g).to(ytr.device)
        for i in range(0, len(ytr), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(head(Ftr[b]), ytr[b]).backward()
            opt.step()
    with torch.no_grad():
        return 100.0 * (head(Fte).argmax(1) == yte).float().mean().item()


def further_training(start_sd, seed, data, device, hidden):
    """The probe on every target, from ``start_sd``; on USPS, whose labels are
    MNIST's digits, also the network as it is (``zero``)."""
    out = {}
    for target in TARGETS:
        model = build(seed, device, hidden)
        model.load_state_dict(start_sd)
        res = {"probe": probe(model, data[target], seed)}
        if target == "usps":
            res["zero"] = evaluate(model, *data[target][2:])[0]
        out[target] = res
    return out


# ---------------------------------------------------------------- records
def save(path, rec):
    # Written whole and then moved into place, so that parallel workers and a
    # network share never leave a half-written file behind.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, path)

