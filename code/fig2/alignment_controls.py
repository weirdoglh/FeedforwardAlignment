"""Figure 2's alignment trajectories: local alignment at every checkpoint.

"Local" alignment is the pairwise quantity: for each pair of hidden neurons,
how similar are their incoming weights, and how similar are their outgoing
weights? Correlating those two numbers over all pairs gives one score per
hidden layer. It is read here in the quadratic form, ``(W W^T)_ij``, on every
checkpoint of the true-label ReLU runs, from epoch 0, for every seed.

Requires ``code/simulations/mlp/train_grid.py --grid activation`` to have been
run. Written to ``processed/fig2/alignment_controls.json``, which
``code/fig2/prepare.py`` reads.

    python code/fig2/alignment_controls.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from lib.config import RunConfig, processed_json
from lib.models import build_model, get_weight_keys
from lib.similarity import COMPONENTS, alignment_metrics
from lib.training import load_run, run_exists

NAME = "alignment_controls"
HIDDEN = (512, 128)
SEEDS = list(range(10))
EPOCHS = 20
SAVE_EVERY = 1


def _bias(state, weight_key):
    """The bias of the layer whose weights are ``weight_key``: appended to each
    incoming row, so every reading here is on the extended vector."""
    return state.get(weight_key.replace(".weight", ".bias"))


def trajectory(payload, weight_keys):
    """``{pair_index: [r per checkpoint]}`` for one run, quadratic form."""
    out = {k: [] for k in range(len(weight_keys) - 1)}
    for state in payload["checkpoints"]:
        for k in out:
            out[k].append(
                alignment_metrics(state[weight_keys[k]], state[weight_keys[k + 1]],
                                  form=COMPONENTS["combined"],
                                  b_pre=_bias(state, weight_keys[k]))["pearson"])
    return out


def main():
    def cfg_for(seed):
        return RunConfig(hidden_sizes=HIDDEN, activation="relu",
                         random_labels=False, seed=seed,
                         epochs=EPOCHS, save_every=SAVE_EVERY)

    missing = [c.tag for s in SEEDS if not run_exists((c := cfg_for(s)).dir(create=False))]
    if missing:
        sys.exit("Missing runs:\n  " + "\n  ".join(missing) + "\n  python "
                 "code/simulations/mlp/train_grid.py --grid activation --epochs "
                 f"{EPOCHS} --save-every 1 --seeds "
                 + " ".join(str(s) for s in SEEDS))

    weight_keys = get_weight_keys(build_model(cfg_for(SEEDS[0])))
    n_pairs = len(weight_keys) - 1
    pair_labels = [f"hidden {k + 1} ({HIDDEN[k]} units)" for k in range(n_pairs)]

    per_seed, epochs = [], None
    for seed in SEEDS:
        payload = load_run(cfg_for(seed).dir())
        per_seed.append(trajectory(payload, weight_keys))
        epochs = payload["epochs"]
    for k in range(n_pairs):
        c = np.array([s[k] for s in per_seed])
        print(f"  {pair_labels[k]:<24}  {c[:, 0].mean():+.3f} -> {c[:, -1].mean():+.3f}")

    results = {
        "seeds": SEEDS, "epochs_trained": EPOCHS, "epochs": epochs,
        "trajectories": {"origin": {str(k): {"combined": [s[k] for s in per_seed]}
                                    for k in range(n_pairs)}},
        "population_names": pair_labels,
    }
    out = processed_json("fig2", NAME)
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
