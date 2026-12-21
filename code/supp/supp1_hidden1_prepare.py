"""Supplementary Figure 1's data -- Figure 2, measured in hidden 1.

    python code/supp/supp1_hidden1_prepare.py

Figure 2 measures hidden 2, the 128-unit layer. This repeats its panels b and
c on hidden 1, the 512-unit layer of the same network: incoming weights
``layers.0.weight``, outgoing ``layers.1.weight``. Same run, same checkpoint,
same code -- ``fig2.prepare``'s measurements and ``fig2.graded.graded`` with
``layer=0`` -- so the one thing that differs from Figure 2 is which population
is read.

The trajectories are not recomputed. Figure 2's data already carries both
populations over all ten seeds, and they are copied from there along with the
clock they run on and panel a's samples.

Writes ``processed/supp1/supp1.json``. Needs Figure 2's data,
``processed/fig2/fig2.json`` (``code/fig2/prepare.py``, then
``code/fig2/graded.py``).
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

from fig2 import prepare as P                                    # noqa: E402
from fig2.graded import graded                                   # noqa: E402

#: The measured population: hidden 1, 512 units.
LAYER = 0
OUT = os.path.join(_ROOT, "processed", "supp1", "supp1.json")

#: Taken from Figure 2's data as they stand.
FROM_FIG2 = ("epochs", "population_names", "trajectories",
             "trajectories_first", "n_seeds", "digits", "trained_epoch")


def main():
    rng = np.random.default_rng(0)
    # Extended incoming matrix [W | b] and the outgoing one, as Figure 2.
    pre0, post0 = P.layer_pair(P.state_dict(P.RUN, "initial"), LAYER)
    pre1, post1 = P.layer_pair(P.state_dict(P.RUN, "trained"), LAYER)
    out = {"run": P.RUN, "layer": LAYER,
           "h": int(pre1.shape[0]), "k": int(post1.shape[0])}

    # Both orders, before and after, in the same order and from the same
    # generator as Figure 2's, so the two are subsampled alike.
    out["scatter_init"] = P.scatter(pre0, post0, rng)
    out["scatter_trained"] = P.scatter(pre1, post1, rng)
    out["first_init"] = P.scatter_first(pre0, post0)
    out["first_trained"] = P.scatter_first(pre1, post1)

    out["strips"] = P.strips(pre1, post1)
    out["graded"] = graded(layer=LAYER, verbose=True)

    fig2 = json.load(open(P.OUT))
    for key in FROM_FIG2:
        out[key] = fig2[key]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    # Removed first: the SMB share does not always truncate on "w".
    if os.path.exists(OUT):
        os.remove(OUT)
    with open(OUT, "w") as fh:
        json.dump(out, fh)

    g = out["graded"]
    print(f"run {P.RUN}   measured: {out['population_names'][LAYER]}"
          f"   h={out['h']}  k={out['k']}")
    print(f"  1st order r: init {out['first_init']['r']:+.4f}"
          f"   trained {out['first_trained']['r']:+.4f}")
    print(f"  2nd order r: init {out['scatter_init']['r']:+.4f}"
          f"   trained {out['scatter_trained']['r']:+.4f}"
          f"   ({out['scatter_trained']['n_pairs']} pairs)")
    print(f"  intact (graded checkpoint): r {g['intact']['r']:+.4f}"
          f"   accuracy {g['intact']['acc']:.2f}%")
    for pop in ("0", "1"):
        f = np.array(out["trajectories_first"][pop])[:, -1]
        q = np.array(out["trajectories"][pop])[:, -1]
        print(f"  pop {pop}  final epoch:  r1 {f.mean():+.3f}"
              f" +/- {f.std(ddof=1):.3f}   r2 {q.mean():+.3f}"
              f" +/- {q.std(ddof=1):.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
