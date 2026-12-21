"""Training loop with per-epoch checkpointing and evaluation.

A single :func:`evaluate` measures the untrained model at "epoch 0" and every
epoch after it, so the two can never drift apart.
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .config import RunConfig, default_device
from .data import mnist_loaders
from .models import build_model, clone_state_dict


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> tuple[float, float]:
    """Return ``(accuracy_percent, mean_loss_per_sample)``."""
    model.eval()
    correct = total = 0
    total_loss = 0.0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        # Weight by batch size: the last batch is usually smaller, and averaging
        # per-batch means would overweight it.
        total_loss += criterion(output, target).item() * target.size(0)
        correct += (output.argmax(dim=1) == target).sum().item()
        total += target.size(0)
    return 100.0 * correct / total, total_loss / total


def checkpoint_epochs(cfg: RunConfig) -> list[int]:
    """The epochs a run keeps a checkpoint of: every one up to 5 (most of the
    movement is in the first two or three), every ``save_every``-th, and the
    last."""
    return [e for e in range(cfg.epochs + 1)
            if e <= 5 or e % cfg.save_every == 0 or e == cfg.epochs]


def train_with_checkpoints(model, cfg: RunConfig, show_progress: bool = True,
                           name: str = "run") -> dict:
    """Train ``model``, recording a checkpoint and metrics at every save point.

    Epoch 0 is always recorded, so the initial (untrained) alignment is part of
    the same trace as the trained one.

    Returns a dict with ``model``, ``checkpoints`` (list of CPU state dicts),
    ``epochs``, and train/test accuracy and loss histories.
    """
    device = default_device()
    train_loader, test_loader = mnist_loaders(
        random_labels=cfg.random_labels,
        seed=cfg.seed,
        input_transform=cfg.input_transform,
    )

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    # Sparse in-degree: each neuron of layer ``in_degree_layer`` keeps only
    # ``in_degree`` of its inputs, fixed at initialization and enforced after
    # every step. At layer 1 it thins the connections between the hidden
    # layers, which is the matrix Figure 5a's alignment is computed from. The
    # free parameter is K, not the layer width.
    in_mask = None
    in_layer = cfg.in_degree_layer
    if cfg.in_degree:
        W0 = model.layers[in_layer].weight
        g = torch.Generator().manual_seed(cfg.seed + 4241)
        k = min(int(cfg.in_degree), W0.shape[1])
        # Built on CPU -- the seeded generator is a CPU generator, and mixing a
        # CPU index tensor into an MPS scatter_ is a hard error.
        idx = torch.argsort(torch.rand(tuple(W0.shape), generator=g), dim=1)[:, :k]
        in_mask = torch.zeros(tuple(W0.shape), dtype=torch.bool)
        in_mask.scatter_(1, idx, True)
        in_mask = in_mask.to(W0.device)
        with torch.no_grad():
            W0.mul_(in_mask)
    criterion = nn.CrossEntropyLoss()
    # A model with a local learning rule (lib/eprop.py) assigns its own update
    # instead of being differentiated; the optimizer then steps it as usual.
    local_rule = hasattr(model, "assign_grads")

    history = {"train_acc": [], "test_acc": [], "train_loss": [], "test_loss": []}
    checkpoints, saved_epochs = [], []
    keep = set(checkpoint_epochs(cfg))

    def record(epoch, train_acc, train_loss):
        test_acc, test_loss = evaluate(model, test_loader, criterion, device)
        history["train_acc"].append(train_acc)
        history["train_loss"].append(train_loss)
        history["test_acc"].append(test_acc)
        history["test_loss"].append(test_loss)
        if epoch in keep:
            checkpoints.append(clone_state_dict({
                k: v.detach().cpu() for k, v in model.state_dict().items()
            }))
            saved_epochs.append(epoch)
        return test_acc, test_loss

    start = time.time()

    # ---- Epoch 0: the untrained model, measured the same way as every other.
    train_acc0, train_loss0 = evaluate(model, train_loader, criterion, device)
    test_acc0, test_loss0 = record(0, train_acc0, train_loss0)
    if show_progress:
        print(
            f"[{name}] epoch  0 | train {train_acc0:5.2f}% / {train_loss0:.4f}"
            f" | test {test_acc0:5.2f}% / {test_loss0:.4f}"
        )

    # ---- Training.
    epoch_iter = range(1, cfg.epochs + 1)
    for epoch in epoch_iter:
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        # Only draw the per-batch bar on a real terminal; redirected to a log
        # file tqdm emits one line per refresh and buries the epoch summaries.
        batches = train_loader
        if show_progress and sys.stderr.isatty():
            batches = tqdm(
                train_loader,
                desc=f"[{name}] epoch {epoch:2d}/{cfg.epochs}",
                leave=False,
                dynamic_ncols=True,
            )

        for data, target in batches:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            if local_rule:
                with torch.no_grad():
                    output = model(data)
                    loss = criterion(output, target)
                model.assign_grads(output, target)
            else:
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
            optimizer.step()
            if in_mask is not None:
                with torch.no_grad():
                    model.layers[in_layer].weight.mul_(in_mask)

            total_loss += loss.item() * target.size(0)
            correct += (output.argmax(dim=1) == target).sum().item()
            total += target.size(0)

        train_acc = 100.0 * correct / total
        train_loss = total_loss / total
        test_acc, test_loss = record(epoch, train_acc, train_loss)

        if show_progress:
            print(
                f"[{name}] epoch {epoch:2d} | train {train_acc:5.2f}% / {train_loss:.4f}"
                f" | test {test_acc:5.2f}% / {test_loss:.4f}"
            )

    elapsed = time.time() - start
    if show_progress:
        print(f"[{name}] done in {elapsed:.1f}s -- final test acc {history['test_acc'][-1]:.2f}%")

    return {
        "model": model,
        "checkpoints": checkpoints,
        "epochs": saved_epochs,
        "elapsed": elapsed,
        **history,
    }


def save_run(result: dict, cfg: RunConfig, out_dir: str, initial_state=None) -> str:
    """Persist a run: checkpoints, final weights, metrics and the config."""
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "checkpoints": result["checkpoints"],
        "epochs": result["epochs"],
        "train_acc": result["train_acc"],
        "test_acc": result["test_acc"],
        "train_loss": result["train_loss"],
        "test_loss": result["test_loss"],
        "elapsed": result.get("elapsed"),
        "config": cfg.to_dict(),
    }
    torch.save(payload, os.path.join(out_dir, "training.pth"))
    torch.save(
        {k: v.detach().cpu() for k, v in result["model"].state_dict().items()},
        os.path.join(out_dir, "model_trained.pth"),
    )
    if initial_state is not None:
        torch.save(initial_state, os.path.join(out_dir, "model_initial.pth"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    return out_dir


def load_run(out_dir: str) -> dict:
    """Load a run saved by :func:`save_run`."""
    payload = torch.load(os.path.join(out_dir, "training.pth"), weights_only=False)
    payload["config"] = RunConfig.from_dict(payload["config"])
    return payload


def run_exists(out_dir: str) -> bool:
    return os.path.exists(os.path.join(out_dir, "training.pth"))


def train_or_load(cfg: RunConfig, force: bool = False,
                  show_progress: bool = True) -> dict:
    """Train a run, or load it from disk if it is already there.

    Makes the analysis scripts idempotent: re-running one costs nothing for the
    runs it has already done. The run's tag leaves ``save_every`` out, so a run
    on disk that lacks a checkpoint this one asks for (Figure 5's grids save
    every 20 epochs, Figures 2-4 every epoch) is trained again.
    """
    out_dir = cfg.dir()
    if run_exists(out_dir) and not force:
        payload = load_run(out_dir)
        if set(checkpoint_epochs(cfg)) <= set(payload["epochs"]):
            payload["out_dir"] = out_dir
            payload["cached"] = True
            return payload

    model = build_model(cfg)
    initial_state = clone_state_dict(
        {k: v.detach().cpu() for k, v in model.state_dict().items()}
    )
    result = train_with_checkpoints(model, cfg, show_progress=show_progress, name=cfg.tag)
    save_run(result, cfg, out_dir, initial_state=initial_state)

    payload = load_run(out_dir)
    payload["out_dir"] = out_dir
    payload["cached"] = False
    return payload
