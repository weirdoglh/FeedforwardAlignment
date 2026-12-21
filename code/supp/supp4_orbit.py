"""Supplementary Figure 4 -- Figure 4b's clouds, for a sigmoid and a linear network.

    python code/fig4/orbit.py                  # once
    python code/supp/supp4_orbit_prepare.py    # once
    python code/supp/supp4_orbit.py

Figure 4b prints one number per basis, the local alignment ``rho``; this shows
what it is the correlation of. Each box is ``G_in`` against ``G_out`` over the
128-unit layer's pairs (4000 drawn), Figure 2's scatter, in the four bases of
Figure 4b: the neuron basis, a Haar-random rotation, and the two ends of the
search on rho. **a** A sigmoid network, chosen as Figure 4b chooses its own.
**b** A linear network, chosen the same way, for which all four bases are the
same function. Laid out as
Supplementary Figures 2 and 3, by the same helper, one row per panel.

Reads ``processed/supp4/supp4.json``.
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

DATA = os.path.join(_ROOT, "processed", "supp4", "supp4.json")
OUT = os.path.join(_ROOT, "figures", "supp")
#: The submission filename, ``figures/FigS4.{pdf,svg,png}``. The script keeps
#: its descriptive name, as the main figures' do.
STEM = "FigS4"

#: Two panels stacked, each one row of four boxes, at Supplementary Figure
#: 3's box size and pitch.
SC, DX = 1.05, 1.52
PANEL_H = panel_height(1, sc=SC)
FIG_W, FIG_H = 180.0 * F.MM, 2 * PANEL_H

#: Each basis as Figure 4b names it.
NAME = {"neuron": "neuron basis", "random": "Haar-random $Q$",
        "max": r"$\rho$ max", "min": r"$\rho$ min"}
ACT_NAME = {"relu": "ReLU", "sigmoid": "Sigmoid", "identity": "Linear"}


def build():
    use_paper_style()
    d = json.load(open(DATA))
    fig, bg = canvas(FIG_W, FIG_H)
    for k, (letter, net) in enumerate(zip("ab", d["networks"])):
        bs = [net["bases"][b] for b in d["bases"]]
        tags = ["%s  (test %.0f%%)" % (NAME[b], r["test_acc"])
                for b, r in zip(d["bases"], bs)]
        rows = [("seed %d" % net["seed"], [r["cloud"] for r in bs],
                 "$G_{in}$", "$G_{out}$", SYM_SECOND)]
        rect = (0.0, FIG_H - (k + 1) * PANEL_H, FIG_W, PANEL_H)
        scatter_grid(fig, bg, rect, letter, tags, rows, sc=SC, dx=DX,
                     title=ACT_NAME[net["act"]])
    problems = validate(fig, bg)
    F.save(fig, OUT, STEM)
    print(f"wrote {OUT}/{STEM}.{{pdf,svg,png}}  "
          f"({FIG_W * 25.4:.0f} x {FIG_H * 25.4:.0f} mm)")
    print("\n".join(["OUTSIDE ITS PANEL:"] + problems) if problems
          else "layout ok: every label inside its panel")


if __name__ == "__main__":
    build()
