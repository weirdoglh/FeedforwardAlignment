"""Supplementary Figure 6 -- reciprocity, the first order and the second
order against progressively constrained baselines, on the flies.

    python code/supp/supp6_rewired_block_prepare.py
    python code/supp/supp6_baselines_prepare.py
    python code/supp/supp6_scatter_prepare.py
    python code/supp/supp6_baselines.py

**a** All three readings, as Figure 7a, FlyWire (five synapses) on the
left and the male CNS (nine) on the right, on one y scale: reciprocity
(diamond), the first order (square) and the second order over every pair
(circle), each observed (open) against four baselines (filled, loosest
left): the degrees alone; and the same with each cell's predicted
transmitter, its neuropil, or both. One key serves every reading. Above each
baseline, the test of a difference (``stars``; Cohen's q is in the
Methods). Every label is a cell's -- the neuropil of most of its outputs (as
a source) or inputs (as a target). Reciprocity is read against the whole
graph rewired within blocks of (source label, target label), so every cell
keeps its degrees and its edges to and from every label; the first order
against the axonal shuffle within each stratum; the second order with each
sample's inputs kept and its outputs rewired within the same blocks
(``supp/supp6_rewired_block_prepare.py``). **b-c** One draw of each, FlyWire
above the male CNS: **b** the first order cell by cell, log in-degree
against log out-degree over every neuron, observed and under each axonal
shuffle, with r over the cells drawn; **c** the second order pair by pair,
as in Figure 7c, every pair of sample 0 sharing a partner on both sides, and
of its rewired graphs, with rho_share over the pairs drawn and each
baseline's per-sample test.

Reads ``processed/supp6/supp6.json`` and ``supp6_scatter_<fly>.{json,npz}``
(``supp6_scatter_prepare.py``).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import pearsonr

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from fig2 import figure as F2                                    # noqa: E402
from fig7 import figure as F7                                    # noqa: E402
#: ``lib/stats.py`` by its path: ``lib/__init__`` imports torch, which the
#: figure environment lacks.
import importlib.util as _ilu                                     # noqa: E402
_spec = _ilu.spec_from_file_location(
    "lib_stats", os.path.join(_ROOT, "lib", "stats.py"))
ST = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(ST)
from style import (ACCENT, FS_SMALL, FS_TEXT, HAIRLINE, INK,     # noqa: E402
                   LETTER_LINE, MUTED, OUT_C, PAD, PAPER, canvas, inset,
                   panel, text_width, use_paper_style, validate)

DATA = os.path.join(_ROOT, "processed", "supp6", "supp6.json")
SCATTER = os.path.join(_ROOT, "processed", "supp6", "supp6_scatter")
OUT = os.path.join(_ROOT, "figures", "supp")
STEM = "FigS6"

MM = 1.0 / 25.4
#: Panel a, the whole width; then two scatter panels, b (first order) and
#: c (second order), each two rows of five squares of ``SIDE``: FlyWire above,
#: the male CNS below, named once at the left of each row. The columns are
#: named once, above the top row; the rows share one x scale, so only the
#: bottom row carries x tick labels and the x label.
A_H = 74.0 * MM
SIDE = 28.0 * MM
SC_LAB = 0.24      # under the bottom row: tick labels and x label
ROW_GAP = 0.07     # between the two rows
COL_TITLE = 0.15   # the column names above the top row
ROW_NAME = 0.16    # the fly's name, left of the y label
SC_TOP, SC_BOT = 0.13, 0.03
SC_H = SC_TOP + COL_TITLE + 2 * SIDE + ROW_GAP + SC_LAB + SC_BOT
FIG_W, FIG_H = 180.0 * MM, A_H + 2 * SC_H
ORDER = ("flywire", "malecns")
#: Each baseline: its colour, its x offset in a group, its name in the key.
#: Loosest left, so a group reads as a staircase up towards the reading. The
#: loosest keeps the degrees alone and Figure 7a's black.
SCHEMES = (("any", INK, -0.15, "Fig. 7a baseline"),
           ("transmitter", MUTED, 0.0, "neurotransmitter"),
           ("neuropil", ACCENT, 0.15, "neuropil"),
           ("type", OUT_C, 0.30, "both"))
#: The three readings, in Figure 7a's order: its key in the data, its mark,
#: its name in the key and its baselines' family.
READINGS = (("reciprocity", "D", "reciprocity", "synapse permutation"),
            ("first_order", "s", "first-order $r$", "axon permutation"),
            ("second_order", "o", "second-order $\\rho$", "output rewiring"))
OBS_X = -0.32
#: Panel a's two axes, FlyWire then the male CNS: the gap between them and
#: the line their titles take.
FLY_GAP = 0.25
FLY_TITLE = 0.17
#: The dots behind each mark: half-width of their horizontal jitter, size and
#: opacity, so 200 overlapping draws read as a cloud.
DOT_W, DOT_S, DOT_A = 0.035, 1.2, 0.35
#: The key: two lines above the axis, the readings then the baselines.
KEY_H = 0.34
KEY_ROW = 0.13


def stars(t):
    """The mark, as Figure 7a's: for the second order, tested sample by
    sample (``mc``), ** when all 25 disjoint samples pass p < 0.01 against
    their own 200 rewirings, otherwise "n.s." (counts and q are
    Supplementary Table 1's); for a reading read whole, ** when its Monte
    Carlo permutation p < 0.01 (``lib.stats.difference_test``,
    uncorrected), "n.s." when not."""
    if "mc" in t:
        return ST.per_sample_mark(t["mc"])
    return ST.mark(t["p_diff"], t["test"])


def panel_a(fig, bg, d):
    """Every reading against its four baselines: FlyWire left, the male CNS
    right, on one y scale."""
    x0, y0, w, h = 0.0, 2 * SC_H, FIG_W, A_H
    panel(bg, x0, y0, w, h, "a")
    top = y0 + h - PAD - LETTER_LINE
    L, R = x0 + PAD, x0 + w - PAD
    y_plot = y0 + PAD + 0.12
    ax_h = top - KEY_H - y_plot - FLY_TITLE
    ax_x = L + F7.A_FURN
    ax_w = (R - 0.03 - ax_x - FLY_GAP) / 2
    axes = [inset(fig, ax_x + g * (ax_w + FLY_GAP), y_plot, ax_w, ax_h)
            for g in range(len(ORDER))]
    rng = np.random.default_rng(0)
    #: The top of each mark and its dots, for the stars above it.
    tops = {}
    for ax, fly in zip(axes, ORDER):
        for j, (src, mk, _, _) in enumerate(READINGS):
            c = d[src][fly]
            x_c = j
            m, e = c["obs"], c.get("obs_sd", 0.0)
            #: Every draw as a dot behind its mean: each sample's reading
            #: (one value where the reading is whole) and each baseline.
            obs = np.asarray(c[SCHEMES[0][0]]["observed"])
            if len(obs) > 1:
                ax.scatter(x_c + OBS_X + rng.uniform(-DOT_W, DOT_W, len(obs)),
                           obs, s=DOT_S, color=INK, alpha=DOT_A, linewidths=0,
                           zorder=3)
            top_obs = max(m + e, obs.max())
            #: The reading, and a rule at its height so each baseline's gap
            #: to it is read against one line.
            ax.plot([x_c + OBS_X, x_c + SCHEMES[-1][2] + 0.06], [m, m],
                    color=HAIRLINE, lw=0.6, zorder=1)
            ax.errorbar([x_c + OBS_X], [m], yerr=[e], fmt="none", ecolor=INK,
                        elinewidth=0.6, capsize=1.2, capthick=0.6, zorder=6)
            ax.scatter([x_c + OBS_X], [m], s=22, marker=mk, facecolor=PAPER,
                       edgecolor=INK, linewidths=0.9, zorder=7)
            for k, col, off, _ in SCHEMES:
                tt = c[k]
                x, bm, be = x_c + off, tt["base_mean"], tt["base_sd"]
                base = np.asarray(tt["baseline"])
                ax.scatter(x + rng.uniform(-DOT_W, DOT_W, len(base)), base,
                           s=DOT_S, color=col, alpha=DOT_A, linewidths=0,
                           zorder=3)
                tops[fly, src, k] = max(top_obs, bm + be, base.max())
                ax.plot([x, x], [bm, m], color=HAIRLINE, lw=0.7, zorder=1)
                ax.errorbar([x], [bm], yerr=[be], fmt="none", ecolor=col,
                            elinewidth=0.6, capsize=1.2, capthick=0.6,
                            zorder=4)
                #: Filled, as large as the reading's open mark and ringed
                #: in paper, so it reads above its own cloud of draws.
                ax.scatter([x], [bm], s=24, marker=mk, facecolor=col,
                           edgecolor=PAPER, linewidths=0.5, zorder=5)
    #: Stars sit a fixed share of the axis above the higher of the reading
    #: and its baseline.
    lo = -0.06
    span = 1.0 - lo
    for i, (ax, fly) in enumerate(zip(axes, ORDER)):
        for j, (src, _, _, _) in enumerate(READINGS):
            for k, _, off, _ in SCHEMES:
                ax.text(j + off, tops[fly, src, k] + 0.025 * span,
                        stars(d[src][fly][k]), fontsize=FS_SMALL, color=INK,
                        ha="center", va="bottom", rotation=90, zorder=8)
        ax.axhline(0, color=HAIRLINE, lw=0.6, zorder=1)
        ax.set_xlim(-0.55, len(READINGS) - 0.55)
        ax.set_ylim(lo, 1.0)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xticks([])
        F7.tidy(ax, ylabel="alignment" if i == 0 else None)
        if i:
            ax.tick_params(labelleft=False)
        bg.text(ax_x + i * (ax_w + FLY_GAP) + ax_w / 2,
                y_plot + ax_h + 0.04, F7.SHORT[fly], fontsize=FS_TEXT,
                color=INK, ha="center", va="bottom")

    def key_at(x, y, mk_, fc, ec, lw, text):
        bg.scatter([x], [y], s=12, marker=mk_, facecolor=fc, edgecolor=ec,
                   linewidths=lw, zorder=6, clip_on=False)
        bg.text(x + 0.07, y, text, fontsize=FS_TEXT, color=INK, ha="left",
                va="center")
        return x + 0.07 + text_width(fig, text, FS_TEXT) + 0.30

    #: Line 1, the readings (open) and what each is read against; line 2,
    #: the four baselines by colour, which every reading shares.
    ky = top - 0.04
    kx = L + F7.A_FURN
    for _, mk, name, base in READINGS:
        kx = key_at(kx, ky, mk, PAPER, INK, 0.8, f"{name} vs {base}")
    ky -= KEY_ROW
    kx = L + F7.A_FURN
    head = "baselines (filled)"
    bg.text(kx - 0.04, ky, head, fontsize=FS_TEXT, color=INK, ha="left",
            va="center")
    kx += text_width(fig, head, FS_TEXT) + 0.20
    for _, col, _, text in SCHEMES:
        kx = key_at(kx, ky, "o", col, col, 0, text)


#: The scatters: the observed graph, then each baseline in its colour. Every
#: cell in b and every pair sharing a partner on both sides in c is drawn,
#: none subsampled; b prints r over the cells drawn, c rho_share over the
#: pairs drawn. Integer counts are jittered by up to half a count before the
#: log, so neighbouring counts meet without a gap.
#: Marker size per row: about 120,000 cells in b, 30,000 pairs in c. That
#: many points overlap into a solid block, so each is shaded by its local
#: density as in Figure 7c (``F7.shaded``), on one scale per row.
S_MARK = {"first_order": 0.9, "second_order": 0.7}


def scatter_sets(z, r, reading):
    """(colour, x, y, value) per plot, jittered on the log scale."""
    rng = np.random.default_rng(0)
    out = []
    for k, col in [("obs", INK)] + [(k, c) for k, c, _, _ in SCHEMES]:
        if reading == "first_order":
            x, y = z["indeg"], z[f"outdeg_{k}"]
        else:
            x, y = z[f"gin_{k}"], z[f"gout_{k}"]
        #: Every cell; every pair sharing a partner on both sides.
        keep = (np.ones(len(x), bool) if reading == "first_order"
                else (x > 0) & (y > 0))
        x, y = x[keep].astype(float), y[keep].astype(float)
        #: Pearson on log(1 + value) over what is drawn: r over every cell;
        #: rho_share over the pairs sharing a partner on both sides
        #: (``graded_<k>`` in the data, checked against it below).
        v = float(pearsonr(np.log1p(x), np.log1p(y)).statistic)
        if reading == "second_order":
            #: Computed here on the pairs drawn; it must be the stored one.
            assert abs(v - r[f"graded_{k}"]) < 1e-6, (k, v, r[f"graded_{k}"])
        out.append((col, F7.jittered(x, rng), F7.jittered(y, rng), v))
    return out


def panel_pair(fig, bg, y0, letter, rows, columns, xlabel, ylabel, sym,
               mark, tests=None):
    """One reading, both flies: ``rows`` is [(fly name, sets)], top first;
    ``columns`` names the five plots of a row. ``tests``, one list per row,
    gives each baseline plot its per-sample test (``lib.stats.per_sample``),
    drawn beside the value: ** or "n.s."."""
    x0, w, h = 0.0, FIG_W, SC_H
    panel(bg, x0, y0, w, h, letter)
    L, R = x0 + PAD + ROW_NAME + F7.A_FURN, x0 + w - PAD - 0.03
    gap = (R - L - 5 * SIDE) / 4
    hi = 1.04 * max(max(x.max(), y.max())
                    for _, ss in rows for _, x, y, _ in ss)
    step = 1.0 if hi > 2.5 else 0.5
    ticks = np.arange(0.0, hi, step)
    grid = np.linspace(0.0, hi, F7.S_BINS + 1)
    y_top = y0 + SC_BOT + SC_LAB + SIDE + ROW_GAP
    for j, name in enumerate(columns):
        bg.text(L + j * (SIDE + gap), y_top + SIDE + 0.03, name,
                fontsize=FS_TEXT, color=INK, ha="left", va="bottom")
    for i, (who, sets) in enumerate(rows):
        y_plot = y_top - i * (SIDE + ROW_GAP)
        bottom = i == len(rows) - 1
        bg.text(x0 + PAD + 0.02, y_plot + SIDE / 2, who, fontsize=FS_TEXT,
                color=INK, ha="left", va="center", rotation=90)
        #: One shading scale per row, as before.
        counts = [F7.cell_counts(x, y, grid) for _, x, y, _ in sets]
        top_n = max(c.max() for c in counts)
        for j, ((col, x, y, v), c) in enumerate(zip(sets, counts)):
            ax = inset(fig, L + j * (SIDE + gap), y_plot, SIDE, SIDE)
            F7.shaded(ax, x, y, c, top_n, col, mark ** 2)
            ax.set_xlim(0.0, hi)
            ax.set_ylim(0.0, hi)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            F7.tidy(ax, xlabel=xlabel if bottom else None,
                    ylabel=ylabel if j == 0 else None)
            if j:
                ax.tick_params(labelleft=False)
            if not bottom:
                ax.tick_params(labelbottom=False)
            label = f"{sym} = {v:.2f}"
            if tests is not None and j:
                t = tests[i][j - 1]
                label += "  " + ST.per_sample_mark(t)
            ax.text(0.04, 0.96, label, transform=ax.transAxes,
                    fontsize=FS_SMALL, color=INK, ha="left", va="top",
                    zorder=5, bbox=dict(facecolor=PAPER, edgecolor="none",
                                        alpha=0.85, pad=0.8))


def build():
    use_paper_style()
    d = json.load(open(DATA))
    fig, bg = canvas(FIG_W, FIG_H)
    panel_a(fig, bg, d)
    rows = []
    for key in ORDER:
        z = np.load(f"{SCATTER}_{key}.npz")
        zr = json.load(open(f"{SCATTER}_{key}.json"))
        rows.append((key, z, zr))
    rungs = [t for _, _, _, t in SCHEMES[1:]]
    first = [(F7.SHORT[key], scatter_sets(z, zr["first_order"],
                                          "first_order"))
             for key, z, zr in rows]
    second = [(F7.SHORT[key], scatter_sets(z, zr["second_order"],
                                           "second_order"))
              for key, z, zr in rows]
    panel_pair(fig, bg, SC_H, "b", first,
               ["observed", READINGS[1][3]] + rungs,
               r"log$_{10}$(1 + indeg)", r"log$_{10}$(1 + outdeg)", "$r$",
               S_MARK["first_order"])
    panel_pair(fig, bg, 0.0, "c", second,
               ["observed", READINGS[2][3]] + rungs,
               r"log$_{10}$(1 + $G_{in}$)", r"log$_{10}$(1 + $G_{out}$)",
               r"$\rho_{\mathrm{share}}$", S_MARK["second_order"],
               #: Each baseline's per-sample test of rho_share (the
               #: value drawn is sample 0's; the test is on 25 others).
               tests=[[d["graded"][key][k]["mc"] for k, _, _, _ in SCHEMES]
                      for key, _, _ in rows])
    problems = validate(fig, bg)
    F2.save(fig, OUT, STEM)
    print(f"wrote {OUT}/{STEM}.{{pdf,svg,png}}  "
          f"({FIG_W * 25.4:.0f} x {FIG_H * 25.4:.0f} mm)")
    print("\n".join(["OUTSIDE ITS PANEL:"] + problems) if problems
          else "layout ok: every label inside its panel")


if __name__ == "__main__":
    build()
