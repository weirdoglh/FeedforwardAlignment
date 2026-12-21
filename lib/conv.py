"""Input-output alignment for convolutional layers.

Nothing about the quantity is specific to fully-connected layers. For a
convolutional population the "neuron" is a **channel**, and the two weight
vectors are its kernel slices:

    conv_pre.weight  : [C1, C0, k, k]   ->  w_in [i]  = weight[i].flatten()
    conv_post.weight : [C2, C1, k, k]   ->  w_out[i]  = weight[:, i].flatten()

so channel i receives with a C0*k*k vector and sends with a C2*k*k one, and
every measure in :mod:`lib.similarity` and :mod:`lib.subspace` applies unchanged
once the two are laid out as ``[C1, d_in]`` and ``[d_out, C1]``.

Two things are different from an MLP and both matter for reading the numbers.

**Normalization layers are a rescaling gauge.** A BatchNorm between the two
convolutions multiplies channel i by ``gamma_i / sqrt(var_i)``. That is exactly
the positive rescaling ``diag(a)`` the report shows the cosine score is blind to
and the eigenspace overlap is not -- so in a BN network the raw weight magnitudes
are not the usage, and an overlap computed from raw kernels is reporting a
convention. :func:`gain_from_stats` gives the multiplier that folds the
normalization back in.

**The global measure needs an explicit k.** In an MLP the natural subspace
dimension is ``k = rank(G_out) = min(d_out, h)``, and for the last hidden layer
that is the number of classes. A convolutional channel sends with a
``C2*k*k``-dimensional vector, which is far larger than the channel count, so
``min(d_out, h) = h`` and the eigenspace overlap is 1 by construction with a
chance level of 1 -- it measures nothing. Use :func:`effective_rank` instead.

**Skip connections make "the next layer" ambiguous.** Within a residual block
``conv1 -> conv2`` is an unambiguous consecutive pair; across blocks the identity
path carries signal that no kernel accounts for. Only within-block pairs are
reported here.
"""

from __future__ import annotations

import numpy as np
import torch


def population_from_weights(W1, W2, gain=None):
    """``(W_pre, W_post)`` from two raw kernel tensors.

    ``W1`` is ``[C1, C0, k, k]`` and ``W2`` is ``[C2, C1, k, k]``; ``gain`` is an
    optional per-channel multiplier (a normalization scale) folded into the
    outgoing side. This is the tensor-level entry point, so a checkpoint can be
    measured without instantiating the model -- useful for architectures whose
    consecutive convolutions are not siblings in the module tree.
    """
    W1 = torch.as_tensor(W1).detach()
    W2 = torch.as_tensor(W2).detach()
    C1 = W1.shape[0]
    if W2.shape[1] != C1:
        raise ValueError(f"channel mismatch: {tuple(W1.shape)} vs {tuple(W2.shape)}")

    W_pre = W1.reshape(C1, -1)                          # [C1, C0*k*k]
    W_post = W2.permute(1, 0, 2, 3).reshape(C1, -1).T   # [C2*k*k, C1]
    if gain is not None:
        W_post = W_post * torch.as_tensor(gain).detach()[None, :]
    return (W_pre.cpu().numpy().astype(np.float64),
            W_post.cpu().numpy().astype(np.float64))


def gain_from_stats(weight, running_var=None, eps: float = 1e-5,
                    n_channels: int | None = None):
    """A normalization layer's per-channel multiplier, from its state-dict
    tensors: ``|gamma| / sqrt(var + eps)``, or None if it does not have one
    entry per channel.

    The absolute value is taken because a negative gamma is a sign flip, and
    both similarity forms here are invariant to a signed permutation.
    """
    g = torch.as_tensor(weight).detach().abs()
    if running_var is not None:
        g = g / torch.sqrt(torch.as_tensor(running_var).detach() + eps)
    if n_channels is not None and g.numel() != n_channels:
        return None
    return g


def effective_rank(G) -> int:
    """Participation ratio of a Gram's spectrum, rounded -- an honest k.

    ``(sum lambda)^2 / sum lambda^2`` counts the directions actually carrying
    variance, which is what ``min(d_out, h)`` stands in for in an MLP and fails
    to stand in for in a convolution.
    """
    ev = np.linalg.eigvalsh(0.5 * (G + G.T))
    ev = ev[ev > 0]
    if ev.size == 0:
        return 1
    return int(max(1, round(float(ev.sum() ** 2 / (ev ** 2).sum()))))


#: Where the HuggingFace ResNet checkpoints keep their bottleneck blocks. Each
#: ``...layers.L.layer.K`` is a conv + normalization + activation, so consecutive
#: convolutions are *not* siblings in the module tree -- hence a finder that
#: works on the checkpoint.
HF_RESNET_BLOCK = "resnet.encoder.stages.{stage}.layers.{layer}"


def hf_resnet_pairs(state_dict, max_stages: int = 8, max_layers: int = 64):
    """Within-block convolution pairs from a HuggingFace ResNet state dict.

    A bottleneck is ``layer.0 -> layer.1 -> layer.2``, giving two consecutive
    pairs and therefore two measurable channel populations per block. The
    ``layer.2 -> next block`` step is skipped because the residual path crosses
    it, and ``shortcut.convolution`` is skipped because it is the downsample.

    Yields dicts with the two kernels, the normalization gain that sits between
    them, and enough naming to identify the population in a table.
    """
    pairs = []
    for stage in range(max_stages):
        for layer in range(max_layers):
            block = HF_RESNET_BLOCK.format(stage=stage, layer=layer)
            convs = [f"{block}.layer.{k}.convolution.weight" for k in (0, 1, 2)]
            if not all(c in state_dict for c in convs):
                continue
            for k in (0, 1):
                pre, post = convs[k], convs[k + 1]
                norm = f"{block}.layer.{k}.normalization."
                gain = None
                if norm + "weight" in state_dict:
                    gain = gain_from_stats(state_dict[norm + "weight"],
                                           state_dict.get(norm + "running_var"),
                                           1e-5, state_dict[pre].shape[0])
                pairs.append({
                    "stage": stage, "block": layer, "position": k,
                    "name": f"s{stage}b{layer}: conv{k + 1}->conv{k + 2}",
                    "channels": int(state_dict[pre].shape[0]),
                    "W_pre": state_dict[pre], "W_post": state_dict[post],
                    "gain": gain,
                })
    return pairs


# ---------------------------------------------------------------- checkpoints
def load_state(path: str) -> dict:
    """A checkpoint's state dict, ``.safetensors`` or ``.pth`` alike."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    return torch.load(path, map_location="cpu")


# ------------------------------------------------------------------- controls
def centre_tap(pairs):
    """The same populations with every spatial extent removed.

    A ResNet-50 bottleneck is 1x1 -> 3x3 -> 1x1, so keeping only the centre tap
    of a 3x3 turns both sides into pure channel-to-channel mixing matrices.
    Whatever alignment survives that cannot be coming from locality: there is no
    spatial structure left for it to come from.
    """
    out = []
    for q in pairs:
        fresh = {}
        for key in ("W_pre", "W_post"):
            W = torch.as_tensor(q[key])
            if W.shape[-1] > 1:
                c = W.shape[-1] // 2
                W = W[..., c:c + 1, c:c + 1].contiguous()
            fresh[key] = W
        out.append({**q, **fresh})
    return out


def untrained_like(pairs, seed: int = 0):
    """Matched control: same shapes, the original ResNet initialisation.

    He et al. (2016) initialise every convolution as in He et al. (2015):
    ``N(0, 2/n)`` with ``n = k*k*C_out`` (fan-out mode), which is also what
    torchvision and the HuggingFace ResNet use. BatchNorm starts at gamma = 1
    and running variance 1, so the gains are unit.

    The point of matching shapes is that the alignment score is not scale free
    -- it depends on ``h`` and on the fan-ins -- so the only honest zero is a
    population of exactly the same geometry that was never trained.
    """
    import math

    g = torch.Generator().manual_seed(seed)
    out = []
    for q in pairs:
        fresh = {}
        for key in ("W_pre", "W_post"):
            W = q[key]
            fan_out = int(W.shape[0] * np.prod(W.shape[2:]))
            std = math.sqrt(2.0 / fan_out)
            fresh[key] = torch.randn(tuple(W.shape), generator=g) * std
        out.append({**q, **fresh, "gain": None})
    return out
