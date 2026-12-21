"""MNIST loading, including the random-label memorization control.

The label shuffle is driven by an explicit seed, so the control can be
reproduced and matched across the models being compared.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from scipy import stats

from .config import DATA_ROOT

# --------------------------------------------------------------------------
# Reshaping the pixel intensity distribution
# --------------------------------------------------------------------------
# MNIST's own non-zero intensities are bounded, left-skewed and pile up at the
# ceiling (29% sit at 1.0). To ask whether a long-tailed input breaks alignment
# we impose a different marginal distribution on those intensities while
# leaving their *rank order* alone -- so which pixels are brighter than which
# is untouched, and all spatial structure is preserved. Only the shape of the
# intensity histogram changes.
#
# Pixels are uint8, so the whole map is a 256-entry lookup table: exact, and
# free at training time.

#: The target is log-normal, named ``lognormal-<sigma>`` for any positive
#: sigma; three sigmas have names of their own.
NAMED_SIGMAS = {"lognormal": 1.0, "lognormal_heavy": 2.0,
                "lognormal_extreme": 3.0}


def _target_quantiles(u: np.ndarray, kind: str) -> np.ndarray:
    """Inverse CDF of the target distribution, evaluated at ``u`` in (0, 1)."""
    if kind in NAMED_SIGMAS:
        return stats.lognorm.ppf(u, s=NAMED_SIGMAS[kind])
    if kind.startswith("lognormal-"):
        return stats.lognorm.ppf(u, s=float(kind.split("-", 1)[1]))
    raise ValueError(f"Unknown input transform {kind!r}: use one of "
                     f"{sorted(NAMED_SIGMAS)} or 'lognormal-<sigma>'")


def build_intensity_lut(images_uint8: np.ndarray, kind: str) -> np.ndarray:
    """256-entry lookup table imposing distribution ``kind`` on non-zero pixels.

    Zero stays zero -- the sparsity pattern is part of the image, not part of
    the intensity distribution. The output is rescaled to the same mean as the
    original non-zero intensities so the input scale, and hence a comparable
    effective learning rate, is preserved.
    """
    if kind == "none":
        return (np.arange(256, dtype=np.float32) / 255.0)

    counts = np.bincount(images_uint8.reshape(-1), minlength=256).astype(np.float64)
    nz_counts = counts.copy()
    nz_counts[0] = 0.0
    total = nz_counts.sum()

    # Midpoint of each level's slot in the empirical CDF of non-zero pixels.
    cdf = np.cumsum(nz_counts) / total
    lower = np.concatenate([[0.0], cdf[:-1]])
    u = np.clip(0.5 * (lower + cdf), 1e-6, 1 - 1e-6)

    values = _target_quantiles(u, kind)
    values = values - values[nz_counts > 0].min()   # start the support at 0
    values = np.maximum(values, 0.0)
    values[0] = 0.0

    # Match the original mean intensity over non-zero pixels.
    orig_mean = (np.arange(256) / 255.0 * nz_counts).sum() / total
    new_mean = (values * nz_counts).sum() / total
    if new_mean > 0:
        values *= orig_mean / new_mean

    return values.astype(np.float32)


class IntensityTransform:
    """Applies a precomputed 256-entry intensity lookup to a uint8 image tensor."""

    def __init__(self, lut: np.ndarray):
        self.lut = torch.as_tensor(lut, dtype=torch.float32)

    def __call__(self, pic):
        # ``pic`` is a PIL image in MNIST's default pipeline.
        arr = torch.as_tensor(np.array(pic, dtype=np.uint8), dtype=torch.long)
        return self.lut[arr].unsqueeze(0)


def mnist_datasets(random_labels: bool = False, seed: int = 0,
                   input_transform: str = "none"):
    """Return ``(train_data, test_data)``.

    With ``random_labels=True`` the *training* labels are permuted with a seeded
    generator; test labels are left intact so test accuracy stays interpretable
    (it should sit at chance, which is the point of the control).
    """
    transform = transforms.ToTensor()
    train_data = datasets.MNIST(DATA_ROOT, train=True, download=True,
                                transform=transform)
    test_data = datasets.MNIST(DATA_ROOT, train=False, download=True,
                               transform=transform)

    if input_transform != "none":
        # The lookup is fitted on the training images only, then applied to
        # both splits -- the test set must not inform the transform.
        lut = build_intensity_lut(train_data.data.numpy(), input_transform)
        train_data.transform = IntensityTransform(lut)
        test_data.transform = IntensityTransform(lut)

    if random_labels:
        g = torch.Generator().manual_seed(seed)
        targets = train_data.targets.clone()
        train_data.targets = targets[torch.randperm(len(targets), generator=g)]

    return train_data, test_data


def mnist_loaders(random_labels: bool = False, seed: int = 0,
                  input_transform: str = "none"):
    """Return ``(train_loader, test_loader)`` with a seeded shuffle order:
    training batches of 64, test batches of 1000."""
    train_data, test_data = mnist_datasets(random_labels, seed, input_transform)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True, generator=g)
    test_loader = DataLoader(test_data, batch_size=1000, shuffle=False)
    return train_loader, test_loader


def as_arrays(dataset, max_samples: int | None = None):
    """Materialize a dataset as ``(X, y)`` numpy arrays in [0, 1], one
    flattened image per row.

    Reads the underlying uint8 tensors directly rather than iterating the
    dataset one ``ToTensor()`` call at a time, which is roughly two orders of
    magnitude faster for the whole 60k training set.
    """
    X = dataset.data.numpy().astype(np.float32) / 255.0
    y = dataset.targets.numpy().astype(np.int64)

    if max_samples is not None and max_samples < len(y):
        rng = np.random.default_rng(0)
        idx = rng.choice(len(y), size=max_samples, replace=False)
        idx.sort()
        X, y = X[idx], y[idx]

    return X.reshape(len(X), -1), y
