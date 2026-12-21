"""Supplementary Figure 1 -- Figure 2, measured in hidden 1.

    python code/supp/supp1_hidden1_prepare.py     # once
    python code/supp/supp1_hidden1.py

Figure 2 reads hidden 2, the 128-unit layer. This is the same reading in
hidden 1, the 512-unit layer of the same network: **a** both orders at epoch 0
and epoch 20 over their trajectories across training, **b** what has to stay
intact, alignment over accuracy. Figure 2 already shows the network and draws
each manipulation, so neither is repeated here; b keeps only a key to the
curves. Panel a is Figure 2's own ``panel_b``, and b is built from the same
pieces as Figure 2's ``panel_c``, so the two sheets differ only in the data.

Reads ``processed/supp1/supp1.json``.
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
from style import (FS_TEXT, INK, LETTER_LINE, PAD, PAPER,        # noqa: E402
                   canvas, panel, use_paper_style, validate)

DATA = os.path.join(_ROOT, "processed", "supp1", "supp1.json")
OUT = os.path.join(_ROOT, "figures", "supp")
#: The submission filename, ``figures/FigS1.{pdf,svg,png}``. The script keeps
#: its descriptive name, as the main figures' do.
STEM = "FigS1"

#: Two 90 x 120 mm columns, the height of Figure 2's right column: a is that
#: column as it stands, and b gives the two measures the same height, stacked.
#: Panel a is Figure 2's panel b, so the figure takes Figure 2b's height.
FIG_W, FIG_H = 180.0 * F.MM, F.B_MM[1] * F.MM
R_A = F._rect(0.0, 0.0, (90.0, F.B_MM[1]))
R_B = F._rect(90.0, 0.0, (90.0, F.B_MM[1]))

#: Panel b, in panel inches: alignment over accuracy on the same shuffled-%
#: axis, so only the lower plot names it. ``B_TOP_XLAB`` is the upper plot's
#: tick numbers, ``B_XLAB`` the lower one's numbers and label.
B_TOP_XLAB, B_GAP, B_XLAB = 0.14, 0.16, 0.27

#: The key, in the alignment plot's axes fraction. It sits in the plot's empty
#: upper half: hidden 1's alignment never rises past 0.39 on an axis that runs
#: to 1, so the curves stay in the lower half.
KEY_X, KEY_Y, KEY_DY, KEY_LEN = 0.42, 0.93, 0.085, 0.07


def panel_a(fig, bg, rect, d):
    F.panel_b(fig, bg, rect, d, letter="a")


def panel_b(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "b", "What has to stay intact")
    top = y0 + h - PAD - LETTER_LINE
    bot = y0 + PAD + B_XLAB
    ph = (top - bot - B_TOP_XLAB - B_GAP) / 2
    px = x0 + PAD + F.D_PLOT_FURN
    pw = w - 2 * PAD - F.D_PLOT_FURN - F.D_TICK_OVER

    axes = []
    for i, (key, _lab, lim, ticks, fmt) in enumerate(F.D_MEASURES):
        py = bot + (1 - i) * (ph + B_TOP_XLAB + B_GAP)
        axes.append(F._graded(fig, bg, px, py, pw, ph, d["graded"], key, lim,
                              ticks, fmt, F.D_XLABEL if i == 1 else None))

    # The key: each curve's own line and marker, and its name on one line.
    ax = axes[0]
    for k, (_, name, _u, _v, _m, (col, ls, lw, mk, ms)) in enumerate(F.SHUFFLES):
        y = KEY_Y - k * KEY_DY
        ax.plot([KEY_X, KEY_X + KEY_LEN], [y, y], transform=ax.transAxes,
                color=col, ls=ls, lw=lw, solid_capstyle="round", clip_on=False)
        ax.plot([KEY_X + KEY_LEN / 2], [y], transform=ax.transAxes,
                marker=mk, markersize=ms, color=col, markerfacecolor=PAPER,
                markeredgewidth=0.5, linestyle="none", clip_on=False)
        ax.text(KEY_X + KEY_LEN + 0.03, y, name.replace("\n", " "),
                transform=ax.transAxes, fontsize=FS_TEXT, color=INK,
                ha="left", va="center")


SPEC = [("a", panel_a, R_A), ("b", panel_b, R_B)]


def build():
    use_paper_style()
    d = json.load(open(DATA))
    fig, bg = canvas(FIG_W, FIG_H)
    for _, fn, rect in SPEC:
        fn(fig, bg, rect, d)
    problems = validate(fig, bg)
    F.save(fig, OUT, STEM)
    print(f"wrote {OUT}/{STEM}.{{pdf,svg,png}}")
    print("\n".join(["OUTSIDE ITS PANEL:"] + problems) if problems
          else "layout ok: every label inside its panel")


if __name__ == "__main__":
    build()
