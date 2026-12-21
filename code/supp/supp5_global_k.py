"""Supplementary Figure 5 -- every reading against the number of cells
sampled, and the subspace alignment S_k at every k.

    python code/supp/supp5_sizes_prepare.py       # panel a
    python code/supp/supp5_global_k_prepare.py
    python code/supp/supp5_global_k.py

Top row, **a**: FlyWire read again by Figure 7a's code with only the number
of cells per sample changed (``supp5_sizes_prepare.py``, 50 samples at
each size): reciprocity, the first order, the second order and the subspace
reading, one box each with its own y axis, observed (open) and against its
own baseline (filled), mean +- s.d. over samples.

Bottom row: Figure 7d reads the subspace alignment
``S_k = ||U_k^T V_k||_F^2 / k`` at one ``k`` per system; b and c read it at
every ``k``. **b** Figure 7d's four network arms, ``k`` = 1 to 10, the rank of
``G_out``; mean +- s.d. over ten seeds. **c** Each connectome's sample 0 on
adjacency, observed (solid) and in its rewired graph (dashed), against ``k``,
with chance ``k/N`` (dotted) and Figure 7d's ``k`` -- the leading directions
carrying half of ``trace(G_out)`` -- marked.

One key, at the top right, serves a and c: observed open and solid, baseline
filled and dashed, chance dotted.

Reads ``processed/supp5/supp5.json`` and
``processed/supp5/supp5_sizes.json``.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from fig2 import figure as F2                                    # noqa: E402
from fig7 import figure as F7                                    # noqa: E402
from style import (ALIGN_LIM, ALIGN_LIM_NEG, ALIGN_TICKS,       # noqa: E402
                   FS_SMALL, FS_TEXT,
                   INK, MUTED, PAD, PAPER, canvas, inset, panel,
                   use_paper_style, validate)

DATA = os.path.join(_ROOT, "processed", "supp5", "supp5.json")
SIZES = os.path.join(_ROOT, "processed", "supp5", "supp5_sizes.json")
OUT = os.path.join(_ROOT, "figures", "supp")
#: The submission filename, ``figures/FigS5.{pdf,svg,png}``.
STEM = "FigS5"

MM = 1.0 / 25.4
#: Two rows: a on top (``TOP_H``), b and c beneath (``BOT_H``).
TOP_H, BOT_H = 40.0 * MM, 47.0 * MM
FIG_W, FIG_H = 180.0 * MM, TOP_H + BOT_H
ORDER = ("celegans", "celegans_male", "flywire", "malecns", "microns")
NAME = {"celegans": "C. elegans herm.", "celegans_male": "C. elegans male",
        "flywire": "FlyWire", "malecns": "MaleCNS", "microns": "MICrONS"}
#: Every box shares one size.
BOX, FURN, XLAB = 0.82, 0.36, 0.30
#: Bottom row: b's box with its own y axis, then c's five sharing one.
GAP = 0.20
B_SEP = 0.30
_BOT = FURN + BOX + B_SEP + FURN + 5 * BOX + 4 * GAP
B_X = (FIG_W - _BOT) / 2 + FURN
C_X = tuple(B_X + BOX + B_SEP + FURN + i * (BOX + GAP) for i in range(5))
#: The b|c boundary, in the space before c's y axis.
BC_W = C_X[0] - FURN - 0.08
#: Top row: a's four boxes, each with its own y axis, from the left edge of
#: the bottom row; the key takes the space to their right.
A_STRIDE = BOX + FURN + 0.18
A_X = tuple(B_X + i * A_STRIDE for i in range(4))
A_W = A_X[3] + BOX + 0.10
DASH = (0, (3.0, 1.6))
#: Panel b's arms, told apart by marker and tone, as Figure 7d's points are
#: all ink there: (marker, colour, line style).
ARM_STYLE = {"linear": ("D", INK, "-"), "sigmoid": ("s", INK, DASH),
             "ReLU": ("o", INK, "-"), "ReLU +DFA": ("^", MUTED, "-")}
SUB_K = r"subspace $S_k$"


def _box(fig, x, y):
    ax = inset(fig, x, y, BOX, BOX)
    ax.set_ylim(*ALIGN_LIM)
    ax.set_yticks(list(ALIGN_TICKS))
    return ax


def _title(bg, x, y, text):
    bg.text(x + BOX / 2, y + BOX + 0.04, text, fontsize=FS_TEXT, color=INK,
            ha="center", va="bottom")


# ------------------------------------------------------------------ panel a
#: Panel a's four readings, in Figure 7a's order and shapes (the subspace
#: reading is panel d's circle there): (key, y label, baseline, marker,
#: size).
A_READINGS = (("reciprocity", "reciprocity", "synapse permutation", "D", 16),
              ("first_order", "first order $r$", "axon permutation", "s", 18),
              ("second_order", r"second order $\rho$", "output rewiring",
               "o", 20),
              ("global", r"subspace $S_k$", "output rewiring",
               "o", 20))
#: Observed and baseline sit either side of each size, so neither hides the
#: other where they agree (the subspace reading).
A_NUDGE = 1.09


def _mean_sd(vals):
    """Mean and s.d. over the samples, or nothing where the reading is not
    defined in every sample -- a small sample of a sparse graph can hold no
    edge, and then has no reciprocity (``null_spread.phi_local``): 11 of
    the 50 at 125 cells, so reciprocity is drawn from 250."""
    v = np.asarray(vals, float)
    if not np.isfinite(v).all():
        return np.nan, np.nan
    return float(v.mean()), float(v.std(ddof=1))


def panel_a(fig, bg, rect, s):
    """FlyWire's four readings against the number of cells per sample."""
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "a")
    rows = s["sizes"]["rows"]
    Ns = sorted(int(k) for k in rows)
    y = y0 + PAD + XLAB
    for c, (key, ylabel, base, mk, size) in enumerate(A_READINGS):
        ax = _box(fig, A_X[c], y)
        ax.set_ylim(*ALIGN_LIM_NEG)
        for side, fc, ls, nudge in (("baseline", INK, DASH, A_NUDGE),
                                    ("observed", PAPER, "-", 1 / A_NUDGE)):
            ms = np.array([_mean_sd(rows[str(N)][key][side]) for N in Ns])
            ok = np.isfinite(ms[:, 0])
            xs = np.array(Ns, float)[ok] * nudge
            ax.plot(xs, ms[ok, 0], color=INK, lw=0.8, ls=ls, zorder=2)
            ax.errorbar(xs, ms[ok, 0], yerr=ms[ok, 1], fmt="none",
                        ecolor=INK, elinewidth=0.6, capsize=1.2,
                        capthick=0.6, zorder=3)
            ax.scatter(xs, ms[ok, 0], s=size, marker=mk, facecolor=fc,
                       edgecolor=INK, linewidths=0.8, zorder=4)
        ax.axhline(0, color=MUTED, lw=0.4, alpha=0.6, zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xlim(Ns[0] / 1.5, Ns[-1] * 1.5)
        ax.set_xticks([125, 1000, 4000])
        ax.set_xticklabels(["125", "1k", "4k"])
        ax.minorticks_off()
        F7.tidy(ax, xlabel="FlyWire cells per sample", ylabel=ylabel)
        ax.tick_params(labelsize=FS_SMALL)
        _title(bg, A_X[c], y, f"vs {base}")


def key(fig, bg, rect, n_sample):
    """The one key for a and c, in the top row's right-hand space."""
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h)
    kx = x0 + 0.10
    ky = y0 + PAD + XLAB + BOX + 0.04
    step = 0.17
    entries = ((PAPER, "-", INK, "observed"),
               (INK, DASH, INK, "baseline"),
               (None, ":", MUTED, "chance $k/N$ (b, c)"))
    for i, (fc, ls, col, text) in enumerate(entries):
        yy = ky - i * step
        bg.plot([kx, kx + 0.24], [yy, yy], color=col, lw=0.8, ls=ls)
        if fc is not None:
            bg.scatter([kx + 0.12], [yy], s=16, marker="o", facecolor=fc,
                       edgecolor=INK, linewidths=0.8, zorder=6)
        bg.text(kx + 0.32, yy, text, fontsize=FS_TEXT, color=INK,
                ha="left", va="center")
    yy = ky - len(entries) * step - 0.08
    bg.text(kx, yy, "a: mean $\\pm$ s.d. (%d samples)\n"
            "c: marks at $k_{1/2}$" % n_sample, fontsize=FS_TEXT,
            color=INK, ha="left", va="top", linespacing=1.3)


# ------------------------------------------------------------------ panel b
def panel_b(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "b")
    y = y0 + PAD + XLAB
    ax = _box(fig, B_X, y)
    for label, v in d["networks"].items():
        mk, c, ls = ARM_STYLE[label]
        k = np.asarray(v["k"])
        m, e = np.asarray(v["mean"]), np.asarray(v["sd"])
        ax.errorbar(k, m, yerr=e, color=c, lw=0.9, ls=ls, marker=mk, ms=2.6,
                    mfc=PAPER, mec=c, mew=0.7, elinewidth=0.5, capsize=1.0,
                    capthick=0.5, label=label)
    N = next(iter(d["networks"].values()))["N"]
    kk = np.arange(1, 11)
    ax.plot(kk, kk / N, color=MUTED, lw=0.6, ls=":", zorder=1)
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks([1, 5, 10])
    F7.tidy(ax, xlabel="$k$", ylabel=SUB_K)
    ax.tick_params(labelsize=FS_SMALL)
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.17), ncol=2,
              fontsize=FS_SMALL, frameon=False, handlelength=1.3,
              handletextpad=0.3, borderaxespad=0.0, labelspacing=0.25,
              columnspacing=0.6)
    _title(bg, B_X, y, "networks  ($N$ = %d)" % N)


# ------------------------------------------------------------------ panel c
def panel_c(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "c")
    y = y0 + PAD + XLAB
    for c, key_ in enumerate(ORDER):
        v = d["connectomes"][key_]
        k = np.asarray(v["k"], float)
        N = v["N"]
        ax = _box(fig, C_X[c], y)
        ax.plot(k, k / N, color=MUTED, lw=0.6, ls=":", zorder=1)
        ax.plot(k, v["rewired"], color=INK, lw=0.8, ls=DASH, zorder=2)
        ax.plot(k, v["observed"], color=INK, lw=1.0, zorder=3)
        kh = v["k_half"]
        #: Observed open, rewired filled, as a's observed and baseline.
        for yy, fc, z in zip(v["at_k_half"], (PAPER, INK), (6, 5)):
            ax.scatter([kh], [yy], s=14, marker="o", facecolor=fc,
                       edgecolor=INK, linewidths=0.8, zorder=z)
        ax.set_xscale("log")
        ax.set_xlim(1, N)
        ax.minorticks_off()
        F7.tidy(ax, xlabel="$k$", ylabel=SUB_K if c == 0 else None)
        ax.tick_params(labelsize=FS_SMALL, labelleft=c == 0)
        _title(bg, C_X[c], y, "%s\n($N$ = %s)" % (NAME[key_], f"{N:,}"))
        #: The k carrying half of trace(G_out), named at the top of the box.
        ax.text(kh * 0.85, 0.98, "$k_{1/2}$ = %d" % kh, fontsize=FS_TEXT,
                color=INK, ha="right", va="top")


def build():
    use_paper_style()
    d = json.load(open(DATA))
    s = json.load(open(SIZES))
    fig, bg = canvas(FIG_W, FIG_H)
    panel_a(fig, bg, (0.0, BOT_H, A_W, TOP_H), s)
    key(fig, bg, (A_W, BOT_H, FIG_W - A_W, TOP_H), s["sizes"]["n_sample"])
    panel_b(fig, bg, (0.0, 0.0, BC_W, BOT_H), d)
    panel_c(fig, bg, (BC_W, 0.0, FIG_W - BC_W, BOT_H), d)
    problems = validate(fig, bg)
    F2.save(fig, OUT, STEM)
    print(f"wrote {OUT}/{STEM}.{{pdf,svg,png}}  "
          f"({FIG_W * 25.4:.0f} x {FIG_H * 25.4:.0f} mm)")
    print("\n".join(["OUTSIDE ITS PANEL:"] + problems) if problems
          else "layout ok: every label inside its panel")


if __name__ == "__main__":
    build()
