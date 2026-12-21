"""Experiment configuration, device selection and canonical output paths.

Training builds each run's directory from :class:`RunConfig`, so that a run is
fully identified by its config and the same run is never written to two
different directories.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict

import torch

# Directory layout ---------------------------------------------------------
# PROJECT_ROOT/
#   code/        every script (see README.md for the figure map)
#   lib/         this package -- every shared function
#   processed/   processed results, one directory per figure
#   figures/     main/ (Fig1-7) and supp/ (FigS1-S6)
#   data/        input data, downloaded by the user (not in the repository)
#   runs/        simulation output: checkpoints (not in the repository)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
RUNS_ROOT = os.path.join(PROJECT_ROOT, "runs", "mlp")
PROCESSED_ROOT = os.path.join(PROJECT_ROOT, "processed")


def default_device() -> torch.device:
    """Best available device: CUDA, then Apple Silicon's MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class RunConfig:
    """Everything that distinguishes one training run from another."""

    hidden_sizes: tuple = (512, 128)
    activation: str = "relu"        # relu | sigmoid | identity
    random_labels: bool = False     # shuffle training labels (memorization control)
    init_mode: str = "rnd"          # rnd | entry-<s>, optionally +"@<c>"
    in_degree: int = 0              # 0 = dense; else synapses per receiving neuron
    #: Which Linear's fan-in ``in_degree`` thins. Figure 5a's density grid sets
    #: 1, the connections *between* the two hidden layers, which is the matrix
    #: the panel measures -- so the mask is on the alignment's own ``W_pre``.
    in_degree_layer: int = 0
    feedback: bool = False          # backward pass uses fixed random B, not W.T
    #: Random e-prop (lib/eprop.py): the output error broadcast to every hidden
    #: population through a fixed random B, gated by a local eligibility trace.
    #: none | deriv (post term phi'(a), Bellec's).
    eprop: str = "none"
    input_transform: str = "none"   # reshape the pixel intensity distribution
    seed: int = 0
    epochs: int = 20
    lr: float = 5e-4
    save_every: int = 1

    @property
    def size_str(self) -> str:
        return "_".join(str(s) for s in self.hidden_sizes)

    @property
    def label_str(self) -> str:
        return "rndlab" if self.random_labels else "origin"

    @property
    def tag(self) -> str:
        """Short unique name, e.g. ``512_128-relu-origin-rnd-s0-e100``.

        The epoch count is part of the tag: without it a 100-epoch run and a
        20-epoch run of the same configuration share a directory, and the
        caching in ``train_or_load`` silently hands back the shorter one.
        """
        # "@" marks an init scale multiplier; it is spelled "x" in the tag so
        # run directories stay plain.
        tag = (
            f"{self.size_str}-{self.activation}-{self.label_str}"
            f"-{self.init_mode.replace('@', 'x')}-s{self.seed}-e{self.epochs}"
        )
        # Only appended when set.
        if self.input_transform != "none":
            tag += f"-{self.input_transform}"
        if self.in_degree:
            tag += f"-k{self.in_degree}"
            if self.in_degree_layer:
                tag += f"l{self.in_degree_layer}"
        if self.feedback:
            tag += "-fa"
        if self.eprop != "none":
            tag += f"-eprop-{self.eprop}"
        return tag

    def dir(self, create: bool = True) -> str:
        """Output directory for this run, created on demand.

        Pass ``create=False`` to ask only where the run *would* live. Probing
        with ``create=True`` litters the runs tree with empty directories for
        configurations that were never trained, which then look like runs.
        """
        path = os.path.join(RUNS_ROOT, self.tag)
        if create:
            os.makedirs(path, exist_ok=True)
        return path

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        fields = {f for f in cls.__dataclass_fields__}
        clean = {k: v for k, v in d.items() if k in fields}
        if "hidden_sizes" in clean:
            clean["hidden_sizes"] = tuple(clean["hidden_sizes"])
        return cls(**clean)


def processed_json(figure: str, name: str) -> str:
    """Path to ``processed/<figure>/<name>.json``, with its directory created."""
    path = os.path.join(PROCESSED_ROOT, figure)
    os.makedirs(path, exist_ok=True)
    return os.path.join(path, f"{name}.json")
