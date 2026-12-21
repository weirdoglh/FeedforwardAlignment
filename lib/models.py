"""MLP definition and construction helpers.

The architecture is entirely determined by the constructor arguments, and the
activation is selected by name so it round-trips through a saved config.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RunConfig

#: ``identity`` makes the network purely linear: the whole MLP collapses to a
#: single linear map, which is the control needed to test whether alignment
#: requires a nonlinearity. Figure 4 adds ``sigmoid`` beside ``relu``, by the
#: symmetry of the hidden layer each leaves intact: ``sigmoid`` (saturating,
#: not odd) leaves permutations; ``relu`` (positively homogeneous) additionally
#: leaves positive rescalings.
ACTIVATIONS = {
    "relu": F.relu,
    "sigmoid": torch.sigmoid,
    "identity": lambda x: x,
}


def get_activation(name: str):
    try:
        return ACTIVATIONS[name]
    except KeyError:
        raise ValueError(
            f"Unknown activation {name!r}; choose from {sorted(ACTIVATIONS)}"
        ) from None


class MLP(nn.Module):
    """Fully connected network of arbitrary depth.

    Parameters
    ----------
    input_dim, output_dim : int
    hidden_sizes : sequence of int
    activation : str
        Applied after every layer except the last.
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_sizes=(512, 128),
        output_dim: int = 10,
        activation: str = "relu",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_sizes = tuple(hidden_sizes)
        self.output_dim = output_dim
        self.activation_name = activation
        self.activation = get_activation(activation)

        self.flatten = nn.Flatten()
        dims = [input_dim, *self.hidden_sizes, output_dim]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )

    def forward(self, x):
        x = self.flatten(x)
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)

    @property
    def weight_keys(self) -> list[str]:
        """Ordered ``*.weight`` state-dict keys, one per Linear layer."""
        return [f"layers.{i}.weight" for i in range(len(self.layers))]

    def extra_repr(self) -> str:
        return f"activation={self.activation_name}"


#: Initializations. ``rnd`` is PyTorch's default and must stay a no-op.
#:
#:   entry-<s>  every weight drawn log-normal in magnitude with a random sign,
#:              rescaled to the default's standard deviation. Heavy tails
#:              *within* a neuron; row norms still concentrate by CLT.
#:
#: A trailing ``@<c>`` multiplies every weight by ``c`` after the mode has been
#: applied. ``entry-<s>`` preserves the default's standard deviation, so it
#: changes the *shape* of the weight distribution and nothing else; ``@<c>`` is
#: the separate knob for its *size*.


def apply_init(model: "MLP", mode: str, seed: int) -> "MLP":
    """Re-initialize every Linear layer in place according to ``mode``."""
    if mode == "rnd":
        return model
    mode, _, scale = mode.partition("@")
    scale = float(scale) if scale else 1.0
    kind, _, s = mode.partition("-")
    if kind != "entry" or not s:
        raise ValueError(f"init_mode must be 'rnd' or 'entry-<s>[@<c>]', "
                         f"got {mode!r}")
    s = float(s)

    g = torch.Generator().manual_seed(seed + 9973)
    for layer in model.layers:
        W = layer.weight.data
        mag = torch.exp(s * torch.randn(W.shape, generator=g))
        sign = torch.where(torch.rand(W.shape, generator=g) < 0.5, -1.0, 1.0)
        new = mag * sign
        # Match the default init's scale so only the shape of the
        # distribution changes, not the size of the forward pass.
        new *= W.std() / new.std()
        W.copy_(new * scale)
    return model


def build_model(cfg: RunConfig, input_dim: int = 784, output_dim: int = 10) -> MLP:
    """Build a model from a config, seeding so the init is reproducible."""
    torch.manual_seed(cfg.seed)
    eprop = cfg.eprop
    if cfg.feedback and eprop != "none":
        raise ValueError("feedback and eprop are two different backward rules; "
                         "set one of them")
    if eprop != "none":
        # Same architecture and forward pass again; no backward pass at all.
        from .eprop import EpropMLP
        model = EpropMLP(
            input_dim=input_dim,
            hidden_sizes=cfg.hidden_sizes,
            output_dim=output_dim,
            activation=cfg.activation,
            eligibility=eprop,
            feedback_seed=cfg.seed,
        )
    elif cfg.feedback:
        # Same architecture and same forward pass; only the backward differs.
        from .feedback import FeedbackMLP
        model = FeedbackMLP(
            input_dim=input_dim,
            hidden_sizes=cfg.hidden_sizes,
            output_dim=output_dim,
            activation=cfg.activation,
            feedback_seed=cfg.seed,
        )
    else:
        model = MLP(
            input_dim=input_dim,
            hidden_sizes=cfg.hidden_sizes,
            output_dim=output_dim,
            activation=cfg.activation,
        )
    return apply_init(model, cfg.init_mode, cfg.seed)


@torch.no_grad()
def get_linear_layers(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    """Ordered ``(name, module)`` pairs for every ``nn.Linear`` in the model."""
    return [
        (name, m) for name, m in model.named_modules() if isinstance(m, nn.Linear)
    ]


def get_weight_keys(model: nn.Module) -> list[str]:
    """Ordered ``*.weight`` keys for every ``nn.Linear`` in the model."""
    return [f"{name}.weight" for name, _ in get_linear_layers(model)]


def clone_state_dict(sd) -> dict:
    return {k: v.detach().clone() for k, v in sd.items()}
