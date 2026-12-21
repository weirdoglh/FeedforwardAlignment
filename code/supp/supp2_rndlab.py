"""Supplementary Figure 2 -- both orders under random labels: epoch 0, peak, epoch 100.

    python code/supp/supp2_rndlab_prepare.py     # once
    python code/supp/supp2_rndlab.py

The clouds behind Figure 3b's random-label curves, on seed 0: **a** hidden 1,
**b** hidden 2, the layer Figure 3b draws. In each panel the top row is the
first order, ``||u_i||`` against ``||v_i||`` over the layer's neurons; the
bottom row the second, ``G_in`` against ``G_out`` over its pairs (4000 drawn).
Columns are initialisation, that layer's own peak (the argmax of its five-seed
mean, from Figure 3's data), and the end of training; the fourth is the row's
alignment over all 100 epochs, every seed and their mean, with the three
columns' epochs marked on the mean. Each box keeps its own
range, because the weights grow about tenfold after the peak.

Reads ``processed/supp2/supp2.json``.
"""

from __future__ import annotations

import json
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from fig2 import figure as F                                     # noqa: E402
from style import (SYM_FIRST, SYM_SECOND, canvas,                # noqa: E402
                   use_paper_style, validate)
from supp.scatter_grid import panel_height, scatter_grid         # noqa: E402

DATA = os.path.join(_ROOT, "processed", "supp2", "supp2.json")
OUT = os.path.join(_ROOT, "figures", "supp")
#: The submission filename, ``figures/FigS2.{pdf,svg,png}``. The script keeps
#: its descriptive name, as the main figures' do.
STEM = "FigS2"

#: One panel per hidden layer, stacked, each two rows of three boxes and the
#: row's alignment over training beside them. Four columns in 180 mm take
#: smaller boxes at a tighter pitch than Supplementary Figure 3's three.
SC, DX = 1.05, 1.52
PANEL_H = panel_height(2, sc=SC)
FIG_W, FIG_H = 180.0 * F.MM, 2 * PANEL_H


def _tag(m):
    lab = {"init": "epoch 0", "peak": "peak, epoch %d" % m["epoch"],
           "end": "epoch %d" % m["epoch"]}[m["name"]]
    return "%s  (train %.0f%%)" % (lab, m["train_acc"])


def build():
    use_paper_style()
    d = json.load(open(DATA))
    fig, bg = canvas(FIG_W, FIG_H)
    for k, (letter, lay) in enumerate(zip("ab", d["layers"])):
        ms = lay["moments"]
        rows = [("first order $r$", [m["first"] for m in ms],
                 r"$\|u_i\|$", r"$\|v_i\|$", SYM_FIRST),
                ("second order $\\rho$", [m["second"] for m in ms],
                 "$G_{in}$", "$G_{out}$", SYM_SECOND)]
        marks = [m["epoch"] for m in ms]
        traj = [{"epochs": d["traj_epochs"], "seeds": lay["trajectory"][key],
                 "marks": marks} for key in ("first", "second")]
        rect = (0.0, FIG_H - (k + 1) * PANEL_H, FIG_W, PANEL_H)
        scatter_grid(fig, bg, rect, letter, [_tag(m) for m in ms], rows,
                     sc=SC, dx=DX, title="Hidden Layer %d" % (lay["layer"] + 1),
                     traj=traj, traj_tag="over training (%d seeds)" % len(d["seeds"]))
    problems = validate(fig, bg)
    F.save(fig, OUT, STEM)
    print(f"wrote {OUT}/{STEM}.{{pdf,svg,png}}  "
          f"({FIG_W * 25.4:.0f} x {FIG_H * 25.4:.0f} mm)")
    print("\n".join(["OUTSIDE ITS PANEL:"] + problems) if problems
          else "layout ok: every label inside its panel")


if __name__ == "__main__":
    build()
