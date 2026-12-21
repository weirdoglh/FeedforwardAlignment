"""Supplementary Figure 3 -- second order under direct random feedback.

    python code/supp/supp3_dfa_prepare.py     # once
    python code/supp/supp3_dfa.py

The clouds behind Figure 3c's DFA readings, on seed 0: **a** hidden 1, **b**
hidden 2. In each panel the top row is ``G_in`` against the forward ``G_out``,
the bottom row ``G_in`` against the feedback matrix's ``G_B``, over the layer's
pairs (4000 drawn). Columns are initialisation, epoch 1, where the alignment
with ``G_B`` reaches its plateau, and epoch 20, Figure 3c's clock. Laid out as
Supplementary Figure 2, by the same helper, with the same fourth column: the
row's alignment over all 20 epochs, every seed of ten and their mean, the
three columns' epochs marked on the mean.

Reads ``processed/supp3/supp3.json``.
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
from style import SYM_SECOND, canvas, use_paper_style, validate  # noqa: E402
from supp.scatter_grid import panel_height, scatter_grid         # noqa: E402

DATA = os.path.join(_ROOT, "processed", "supp3", "supp3.json")
OUT = os.path.join(_ROOT, "figures", "supp")
#: The submission filename, ``figures/FigS3.{pdf,svg,png}``. The script keeps
#: its descriptive name, as the main figures' do.
STEM = "FigS3"

#: One panel per hidden layer, stacked, each two rows of three boxes and the
#: row's alignment over training beside them, at Supplementary Figure 2's size.
SC, DX = 1.05, 1.52
PANEL_H = panel_height(2, sc=SC)
FIG_W, FIG_H = 180.0 * F.MM, 2 * PANEL_H


def _tag(m):
    return "epoch %d  (test %.0f%%)" % (m["epoch"], m["test_acc"])


def build():
    use_paper_style()
    d = json.load(open(DATA))
    fig, bg = canvas(FIG_W, FIG_H)
    for k, (letter, lay) in enumerate(zip("ab", d["layers"])):
        ms = lay["moments"]
        rows = [("against $G_{out}$", [m["out"] for m in ms],
                 "$G_{in}$", "$G_{out}$", SYM_SECOND),
                ("against $G_B$", [m["fb"] for m in ms],
                 "$G_{in}$", "$G_B$", SYM_SECOND)]
        marks = [m["epoch"] for m in ms]
        traj = [{"epochs": d["traj_epochs"], "seeds": lay["trajectory"][key],
                 "marks": marks} for key in ("out", "fb")]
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
