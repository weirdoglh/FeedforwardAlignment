"""Figure 1 -- what second-order structure is, and where it comes from.

Plasticity rewrites the connection matrix, and some structure in it appears,
some is worn away, and some never mattered (a). The rest of the figure says
what that structure *is*. A layered network's connection matrix is
block-structured, and a hidden cell's incoming row and outgoing column lie in
two different layers' weights (b, the feedforward setting). That row and
column are the cell's identity, laid out so that two cells' vectors of one
side sit side by side (c). Comparing them along a row gives the two relations
between cells of one layer, input and output similarity, each a kernel whose
terms are motifs; in a trained network they fill G_in and G_out, whose
diagonal is the first-order relation and whose off-diagonal the second (d).

The top row is a, b, c; d is the whole bottom row, the Gram matrices drawn by
``fig2.figure.panel_gram`` from ``processed/fig2/fig2.json`` (run
``code/fig2/prepare.py`` first) with each relation's motif beside its matrix.
a is drawn from ``toy.toy_trajectory`` and b, c from ``toy.toy_feedforward``,
both log-normal; nothing is drawn by hand.

    python code/fig1/figure.py
"""

from __future__ import annotations

import os
import sys

import matplotlib as mpl
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from style import (EMPTY, FS_TEXT, HAIRLINE, HUB, IN_C,
                   INK, MUTED, OUT_C, PAD, PAPER, W_CMAP,
                   bare, canvas, frame, inset, node, panel,
                   use_paper_style, validate)
from fig1.toy import toy_feedforward, toy_trajectory
from fig2 import figure as fig2

MM = 1.0 / 25.4

#: The figure is 180 x 102 mm, Nature's double-column measure, in two rows.
#: The top row is the setting: plasticity rewriting W (a), the matrix of a
#: layered network (b) and two cells' identities read off it (c). The bottom
#: row is what is made of them: the two relations, each beside the matrix a
#: trained layer fills (d).
ROW_T_MM, ROW_B_MM = 50.0, 52.0

#: Panel sizes in millimetres.
A_MM = (64.0, ROW_T_MM)
B_MM = (65.0, ROW_T_MM)
C_MM = (51.0, ROW_T_MM)
D_MM = (180.0, ROW_B_MM)
FIG_MM = (180.0, ROW_T_MM + ROW_B_MM)
FIG_W, FIG_H = FIG_MM[0] * MM, FIG_MM[1] * MM

OUT = os.path.join(_ROOT, "figures", "main")
#: The submission filename. The composite is written as
#: ``figures/main/Fig1.{pdf,svg,png}``; the SCRIPT keeps its descriptive name,
#: because a file called ``Fig4.py`` says nothing about what is in it and
#: the figure order is the one thing about a manuscript that moves.
STEM = "Fig1"


def _rect(x_mm, y_mm, size_mm):
    return (x_mm * MM, y_mm * MM, size_mm[0] * MM, size_mm[1] * MM)


#: Panel rectangles in the composite, in inches: ``(x, y, w, h)``. Both rows
#: are laid edge to edge and both come to 180 mm. No gutters: each panel
#: already keeps a 2 mm boundary, so abutting panels put 4 mm of white between
#: their contents.
R_A = _rect(0.0, ROW_B_MM, A_MM)
R_B = _rect(A_MM[0], ROW_B_MM, B_MM)
R_C = _rect(A_MM[0] + B_MM[0], ROW_B_MM, C_MM)
R_D = _rect(0.0, 0.0, D_MM)

#: Panel a is black and white throughout -- no colour at all, not even to mark
#: which synapses are changing. The project's MUTED and HAIRLINE are a slate
#: that reads faintly blue in print, so the panel uses neutral greys instead.
#: The rest of the figure keeps the motif palette.
EMPTY_BW = "#f1f1f1"
BW_GREY = "#767676"
BW_HAIR = "#b8b8b8"
GREY_W = mpl.colors.LinearSegmentedColormap.from_list(
    "grey_w", ["#d4d4d4", "#1b1b1b"])


def cells(bg, x, y, w, h, values, vmax, horizontal=True):
    """A row or column of weight cells: a vector of b's matrix as a strip."""
    n = len(values)
    for k, v in enumerate(values):
        if horizontal:
            xy, cw, chh = (x + k * w / n, y), w / n, h
        else:
            xy, cw, chh = (x, y + (n - 1 - k) * h / n), w, h / n
        bg.add_patch(Rectangle(xy, cw, chh, edgecolor=PAPER, lw=0.3,
                               facecolor=EMPTY if v <= 0 else W_CMAP(v / vmax)))


def thumbnail(fig, bg, x, y, size, M, vmax):
    """A small weight matrix, standing for ``W`` at one moment in time.

    One grey ramp for every synapse, on a scale shared across the four frames,
    so a cell's darkness is its weight and darkness means the same thing in
    every frame. The scale is a power norm because the weights are log-normal:
    on a linear ramp the median synapse lands at 0.08 of it and the whole
    matrix washes out to near-white.
    """
    ax = inset(fig, x, y, size, size)
    ax.set_facecolor(EMPTY_BW)
    ax.imshow(np.ma.masked_where(M <= 0, M), cmap=GREY_W,
              norm=mpl.colors.PowerNorm(0.5, vmin=0, vmax=vmax),
              interpolation="nearest")
    bare(ax)
    frame(ax, BW_HAIR, 0.6)


# ------------------------------------------------------------------ panel a
#: Where the four moments sit across panel a, in inches from the panel's left
#: edge. The matrices above the time axis and the curves below it are placed
#: from this one list, so a tick on the axis is a moment for both halves.
A_SIZE = 0.42
#: The row starts at the panel boundary and its last matrix is centred at
#: ``A_LAST_C``, which is set by what has to fit to the right of it: the three
#: curve names, direct-labelled beside the ends of their curves, of which
#: "diminishes" is the widest at 0.46 in.
A_LAST_C = 1.92
A_XS = tuple(PAD + k * (A_LAST_C - PAD - A_SIZE / 2) / 3 for k in range(4))
A_CENTRES = tuple(x + A_SIZE / 2 for x in A_XS)
A_LABEL_X = A_LAST_C + 0.04

#: The time axis: where the rule starts, where its arrow head ends, and the
#: height it is drawn at. Everything else in panel a hangs off these.
A_AXIS_X0, A_AXIS_X1 = 0.20, 2.10
A_AXIS_Y = 1.24
#: The row of matrices, and the line of type over it.
A_MAT_Y, A_TITLE_Y = 1.28, 1.86
A_TICK = 0.05           # half-length of a tick, so it reads up *and* down


def time_axis(bg, x0, y0):
    """One rule with four ticks, shared by the matrices above and the curves
    below.

    The ticks carry no labels on purpose. A moment is identified by *where* it
    is -- the matrix directly above the tick, the point on the curves directly
    below it -- so naming it would add a symbol to look up rather than a
    shorter path to the same place. The tick crosses the rule instead of
    hanging under it, because it belongs to both halves of the panel.
    """
    y = y0 + A_AXIS_Y
    bg.add_patch(FancyArrowPatch(
        (x0 + A_AXIS_X0, y), (x0 + A_AXIS_X1, y), arrowstyle="-|>",
        mutation_scale=7, linewidth=0.7, color=INK, shrinkA=0, shrinkB=0,
        zorder=4))
    for c in A_CENTRES:
        bg.plot([x0 + c, x0 + c], [y - A_TICK, y + A_TICK], color=INK,
                lw=0.7, solid_capstyle="butt", zorder=4)
    bg.text(x0 + A_AXIS_X1 + 0.06, y, "time", fontsize=FS_TEXT, color=INK,
            ha="left", va="center")


def panel_a(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "a")

    # One network at four moments. Most of the anatomy holds, so "the same
    # synapse" means something across the sequence; nine connections are made
    # and nine lost along the way, three of each between consecutive frames,
    # and every surviving weight moves. The whole matrix is drawn -- see
    # toy_trajectory for why a corner of a larger one would not do.
    Ws = toy_trajectory()
    vmax = max(float(W.max()) for W in Ws) or 1.0

    bg.text(x0 + (A_CENTRES[0] + A_CENTRES[-1]) / 2, y0 + A_TITLE_Y,
            "plastic connections", fontsize=FS_TEXT, color=INK,
            ha="center", va="top")
    for k, xa in enumerate(A_XS):
        thumbnail(fig, bg, x0 + xa, y0 + A_MAT_Y, A_SIZE, Ws[k], vmax)
    time_axis(bg, x0, y0)

    # The curves hang under that same rule, so the axes is laid out in the
    # panel's own inches: its x limits are the rule's, and a curve runs from
    # the first tick to the last.
    ax = inset(fig, x0 + A_AXIS_X0, y0 + PAD,
               A_AXIS_X1 - A_AXIS_X0, A_AXIS_Y - PAD)
    ax.set_xlim(A_AXIS_X0, A_AXIS_X1)
    xs = np.linspace(A_CENTRES[0], A_CENTRES[-1], 200)
    t = np.linspace(0, 1, 200)
    # Monochrome and all solid: each curve is named beside its own end, so it
    # needs neither a colour nor a dash pattern of its own, and three line
    # styles in an axes this small read as texture rather than as three fates.
    # The names sit clear of the plot, to the right of the curves rather than
    # over them, which is what A_LAST_C reserves the room for.
    curves = [(0.06 + 0.74 / (1 + np.exp(-11 * (t - 0.45))), "emerges"),
              (0.42 + 0.012 * np.sin(9 * t), "irrelevant"),
              (0.80 * np.exp(-3.1 * t) + 0.05, "diminishes")]
    for yv, lab in curves:
        ax.plot(xs, yv, color=INK, lw=1.2)
        ax.text(A_LABEL_X, yv[-1], lab, fontsize=FS_TEXT, color=BW_GREY,
                ha="left", va="center", clip_on=False)
    ax.set_ylim(-0.08, 0.98)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.patch.set_alpha(0)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    # The y limits leave room under the lowest curve for the "diminishes"
    # label; bounding the spine to the data keeps that room from showing up as
    # a bare rule hanging below the plot.
    ax.spines["left"].set_bounds(0.0, 0.88)
    ax.set_ylabel("connection structure", fontsize=FS_TEXT, color=INK,
                  labelpad=2.0)


# ------------------------------------------------------------------ panel b
#: Panel b is the network's matrix. The network is layered and the matrix is
#: over all of its cells, numbered layer by layer, so the only non-empty
#: blocks are those just below the diagonal, each a layer's weight matrix. A
#: hidden cell's row then lies in the block from the layer below and its
#: column in the block into the layer above: ``u`` and ``v`` are a row of
#: ``W_l`` and a column of ``W_{l+1}``, two different weight matrices, which
#: is the feedforward setting of every alignment in the paper. The marked
#: cells are in hidden 1.
FF_SIZES = (7, 6, 5, 3)
FF_NAMES = ("input", "hidden 1", "hidden 2", "output")
FF_LAYER = 1             # the layer whose cells are marked
FF_IJ = (1, 3)           # i and j, as positions within that layer

#: Line styles for the two cells, in the matrix and in the strips alike.
LS_I = "-"
LS_J = (0, (3.0, 1.6))

#: Matrix geometry, in panel inches. The matrix is 14 rows by 18 columns once
#: the empty input row and output column are dropped, and ``CELL`` is as large
#: as the panel's width allows for 18 columns. The top of the matrix leaves the
#: letter's line to "presynaptic" and one line under it to the layer names.
CELL = 0.095
MAT_TOP = PAD + 0.20 + 0.14
B_MX = 0.76              # the matrix's left edge; the row names sit left of it
FF_NAME_GAP = 0.05
FF_POST_X = 0.15         # the rotated "postsynaptic", from the panel edge


def _ff_matrix(fig, bg, x0, y0, h, d):
    """The layered network's matrix, two hidden cells' rows and columns
    marked."""
    W, st = d["ff"], d["ff_starts"]
    nn = W.shape[0]
    # The input layer's row and the output layer's column are dropped: the
    # input receives nothing and the output sends nothing, so both are empty
    # by construction and only cost space. The axes keep the
    # whole matrix's indices and are cropped by their limits, so every mark
    # below is placed in the cell numbering of the full network.
    r0, c1 = st[1], st[-2]               # first row shown, columns shown
    ms_w, ms_h = c1 * CELL, (nn - r0) * CELL
    mx, my = x0 + B_MX, y0 + h - MAT_TOP - ms_h

    ax = inset(fig, mx, my, ms_w, ms_h)
    ax.set_facecolor(EMPTY)
    ax.imshow(np.ma.masked_where(W <= 0, W), cmap=W_CMAP, vmin=0,
              vmax=1.0, interpolation="nearest")
    for k in range(nn + 1):
        ax.axhline(k - 0.5, color=PAPER, lw=0.45, zorder=3)
        ax.axvline(k - 0.5, color=PAPER, lw=0.45, zorder=3)
    # The layers' boundaries, over the white cell separators, so the block
    # structure reads before the cells do.
    for s in st[1:-1]:
        ax.axhline(s - 0.5, color=HAIRLINE, lw=0.8, zorder=4)
        ax.axvline(s - 0.5, color=HAIRLINE, lw=0.8, zorder=4)
    ax.set_xlim(-0.5, c1 - 0.5)
    ax.set_ylim(nn - 0.5, r0 - 0.5)
    bare(ax)
    frame(ax, HAIRLINE, 0.6)

    # Cell i's row runs only across the block from the layer below (its u, a
    # row of W_l) and its column only down the block into the layer above
    # (its v, a column of W_{l+1}); everywhere else both are empty.
    l = FF_LAYER
    lo, hi = st[l - 1], st[l]            # columns of the layer below
    vlo, vhi = st[l + 1], st[l + 2]      # rows of the layer above
    for pos, name, ls in ((FF_IJ[0], "i", LS_I), (FF_IJ[1], "j", LS_J)):
        c = st[l] + pos
        ax.add_patch(Rectangle((lo - 0.5, c - 0.5), hi - lo, 1, fill=False,
                               edgecolor=IN_C, linewidth=1.3, linestyle=ls,
                               zorder=5, clip_on=False))
        ax.add_patch(Rectangle((c - 0.5, vlo - 0.5), 1, vhi - vlo, fill=False,
                               edgecolor=OUT_C, linewidth=1.3, linestyle=ls,
                               zorder=5, clip_on=False))
        # The labels sit in the empty blocks beside the marks: u right of its
        # row, v under its column.
        ax.text(hi - 0.5 + 0.25, c, "$u_%s$" % name, fontsize=FS_TEXT,
                color=IN_C, ha="left", va="center", zorder=6)
        ax.text(c, vhi - 0.5 + 0.2, "$v_%s$" % name, fontsize=FS_TEXT,
                color=OUT_C, ha="center", va="top", zorder=6)

    # Layer names: down the left for the postsynaptic side, across the top
    # for the presynaptic side, each centred on its block.
    for k, name in enumerate(FF_NAMES):
        mid = (st[k] + st[k + 1]) / 2
        if k > 0:                         # a row of blocks is shown
            bg.text(mx - FF_NAME_GAP, my + ms_h - (mid - r0) * CELL, name,
                    fontsize=FS_TEXT, color=INK, ha="right", va="center")
        if k < len(FF_NAMES) - 1:         # a column of blocks is shown
            bg.text(mx + mid * CELL, my + ms_h + 0.04, name,
                    fontsize=FS_TEXT, color=INK, ha="center", va="bottom")
    bg.text(mx + ms_w / 2, y0 + h - PAD, "presynaptic", fontsize=FS_TEXT,
            color=MUTED, ha="center", va="top")
    bg.text(x0 + PAD + FF_POST_X, my + ms_h / 2, "postsynaptic",
            fontsize=FS_TEXT, color=MUTED, ha="right", va="center",
            rotation=90)


def _ff_matrix_vectors(W, st):
    """u (a row of W_l) and v (a column of W_{l+1}) of the two marked cells,
    for panel c; the same slices ``_ff_matrix`` marks."""
    l = FF_LAYER
    return {name: (W[st[l] + pos, st[l - 1]:st[l]],
                   W[st[l + 1]:st[l + 2], st[l] + pos])
            for pos, name in zip(FF_IJ, "ij")}


def panel_b(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "b", "The matrix of a layered network")
    _ff_matrix(fig, bg, x0, y0, h, d)


# ------------------------------------------------------------------ panel c
#: Panel c is the two marked cells as identities, laid out as a grid: one
#: column per cell (a soma over its bracketed pair of vectors), one row per
#: side. Each vector keeps the orientation it has in b -- ``u`` a horizontal
#: row, ``v`` a vertical column -- so a strip here is recognisably the strip
#: marked there. The grid
#: is the point of the layout: a relation between the two cells compares
#: *along a row* -- u with u, v with v -- and the coloured tilde between the
#: columns in each row is that comparison, named and measured in d.
ID_CELL = 0.09           # a strip cell; u has 7, v 5
ID_SH = 0.15             # strip thickness
ID_ROWLAB_X = PAD + 0.02 # "u" and "v", down the left
ID_COL_X = (0.36, 1.29)  # the two columns' left edges, from the panel edge
ID_DOT_Y = 1.66          # the somata
ID_U_Y = 1.30            # centre of the u row
ID_V_TOP = 0.98          # top of the v columns
ID_BR = 0.06             # bracket clearance around the strips
#: The comparison mark between the columns: one period of a sine, drawn, so
#: its length is the gap it has to span rather than a glyph's point size.
REL_LEN = 0.20
REL_AMP = 0.035
REL_LW = 1.4


def bracket(bg, x0, x1, y0, y1, lw=0.8, tick=0.055):
    """A pair of square brackets around the box ``(x0, y0)-(x1, y1)``."""
    for x, side in ((x0, 1.0), (x1, -1.0)):
        bg.plot([x, x], [y0, y1], color=INK, lw=lw, solid_capstyle="butt",
                zorder=5)
        for y in (y0, y1):
            bg.plot([x, x + side * tick], [y, y], color=INK, lw=lw,
                    solid_capstyle="butt", zorder=5)


def _identity(bg, x, y0, name, u, v, ls):
    """One column: the soma, and a bracket around u (a row) and v (a column
    centred under it), each framed in the line style it carries in b.
    Returns the v column's vertical centre."""
    uw = len(u) * ID_CELL
    vh = len(v) * ID_CELL
    cx = x + uw / 2
    bg.add_patch(Circle((cx, y0 + ID_DOT_Y), 0.052, facecolor=INK,
                        edgecolor="none", zorder=5))
    bg.text(cx + 0.09, y0 + ID_DOT_Y, "$%s$" % name, fontsize=FS_TEXT,
            color=INK, ha="left", va="center")
    uy = y0 + ID_U_Y - ID_SH / 2
    cells(bg, x, uy, uw, ID_SH, u, 1.0, horizontal=True)
    bg.add_patch(Rectangle((x, uy), uw, ID_SH, fill=False, edgecolor=IN_C,
                           lw=1.1, linestyle=ls))
    vx, vy = cx - ID_SH / 2, y0 + ID_V_TOP - vh
    cells(bg, vx, vy, ID_SH, vh, v, 1.0, horizontal=False)
    bg.add_patch(Rectangle((vx, vy), ID_SH, vh, fill=False, edgecolor=OUT_C,
                           lw=1.1, linestyle=ls))
    bracket(bg, x - ID_BR / 2, x + uw + ID_BR / 2, vy - ID_BR,
            uy + ID_SH + ID_BR)
    return vy + vh / 2


def panel_c(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "c", "Two identities")
    vecs = d["vecs"]
    for xc, name, ls in ((ID_COL_X[0], "i", LS_I), (ID_COL_X[1], "j", LS_J)):
        vc = _identity(bg, x0 + xc, y0, name, *vecs[name], ls)
    uw = len(vecs["i"][0]) * ID_CELL

    # Row names, and the comparison in each row, centred between brackets.
    gx = x0 + (ID_COL_X[0] + uw + ID_COL_X[1]) / 2
    t = np.linspace(0.0, 1.0, 120)
    for yc, lab, col in ((y0 + ID_U_Y, "$u$", IN_C), (vc, "$v$", OUT_C)):
        bg.text(x0 + ID_ROWLAB_X, yc, lab, fontsize=FS_TEXT, color=col,
                ha="left", va="center")
        bg.plot(gx + REL_LEN * (t - 0.5), yc + REL_AMP * np.sin(2 * np.pi * t),
                color=col, lw=REL_LW, solid_capstyle="round", zorder=4)
        # The comparison is the kernel of d, named over its tilde.
        bg.text(gx, yc + REL_AMP + 0.04, "$K_p$", fontsize=FS_TEXT,
                color=col, ha="center", va="bottom")


# ------------------------------------------------------------------ panel d
#: Panel d is the bottom row: each relation of c beside the matrix it fills.
#: The Gram matrices are drawn by Fig. 2's own code from Fig. 2's data, so the
#: two figures cannot disagree; ``panel_gram`` centres them in the full width,
#: and the free flanks either side carry the relations -- input similarity
#: (divergent motif, partner m sending to both) left of G_in, output
#: similarity (convergent motif, both sending to m) right of G_out. Each
#: motif is one term of the kernel in the matrix's title, one per partner m.
#: Each edge is coloured by the vector it belongs to: an edge arriving at i or
#: j is part of its u (IN_C), one leaving is part of its v (OUT_C).
G_SIZE, G_GAP = 1.60, 0.95
D_MOTIF_S = 1.35         # motif scale
D_GLOSS_DY = 0.42        # gloss above the motif centre
D_NAME_DY = 0.40         # shape name below it


def _motif(bg, shape, cx, cy, color, s=1.0, r=0.045):
    """One motif cartoon centred at ``(cx, cy)``: a partner m above the pair
    with edges out to both (divergent), or below it with edges in from both
    (convergent)."""
    if shape not in ("divergent", "convergent"):
        raise ValueError(f"unknown motif shape {shape!r}")
    dx, dy = 0.20 * s, 0.13 * s

    def link(p, q):
        bg.add_patch(FancyArrowPatch(
            p, q, arrowstyle="-|>", mutation_scale=6.0, linewidth=1.1,
            color=color, shrinkA=r * 72, shrinkB=r * 72 + 1.2, zorder=4))

    if shape == "divergent":
        k, i, j = (cx, cy + dy), (cx - dx, cy - dy), (cx + dx, cy - dy)
        link(k, i); link(k, j)
    else:
        i, j, k = (cx - dx, cy + dy), (cx + dx, cy + dy), (cx, cy - dy)
        link(i, k); link(j, k)

    node(bg, *k, r=r, label="m", fill=HUB, edge=HUB, label_color=PAPER)
    node(bg, *i, r=r, label="i")
    node(bg, *j, r=r, label="j")


def _relation(bg, cx, cy, shape, gloss, color):
    bg.text(cx, cy + D_GLOSS_DY, gloss, fontsize=FS_TEXT, color=color,
            ha="center", va="bottom", fontweight="bold")
    _motif(bg, shape, cx, cy, color, s=D_MOTIF_S)
    bg.text(cx, cy - D_NAME_DY, shape, fontsize=FS_TEXT, color=color,
            ha="center", va="top")


def panel_d(fig, bg, rect, d):
    x0, y0, w, h = rect
    fig2.panel_gram(fig, bg, rect, d["fig2"], letter="d", size=G_SIZE,
                    gap=G_GAP)
    # The same geometry panel_gram lays the matrices out with.
    xl = x0 + PAD + ((w - 2 * PAD) - (2 * G_SIZE + G_GAP)) / 2
    xr = xl + 2 * G_SIZE + G_GAP
    my = y0 + h / 2 - (G_SIZE + fig2.B_LAB_GAP + fig2.B_LAB_H) / 2
    cy = my + G_SIZE / 2
    _relation(bg, (x0 + PAD + xl) / 2 + 0.06, cy, "divergent",
              "input similarity", IN_C)
    _relation(bg, (xr + x0 + w - PAD) / 2 - 0.06, cy, "convergent",
              "output similarity", OUT_C)


# ------------------------------------------------------------------ assembly
SPEC = [("a", panel_a, R_A), ("b", panel_b, R_B), ("c", panel_c, R_C),
        ("d", panel_d, R_D)]


#: Vector files still carry rasters: an ``imshow``'d matrix is an image, and
#: the backend writes it at the *figure* dpi, which defaults to 100. At panel
#: size that put the four matrices of a into an 11 mm box at 44 x 44 px --
#: about 100 dpi, well under the 300 a journal asks of a halftone, and enough
#: to make 12 nearest-neighbour cells land on uneven pixel boundaries. Passing
#: ``dpi`` to the vector saves as well fixes it: the trim size is set by
#: ``figsize`` in inches and does not move (checked against ``/MediaBox``),
#: only the embedded images get more pixels.
RASTER_DPI = 600


def save(fig, folder, stem):
    os.makedirs(folder, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(folder, f"{stem}.{ext}"), dpi=RASTER_DPI)


def build_composite(d):
    fig, bg = canvas(FIG_W, FIG_H)
    for _, fn, rect in SPEC:
        fn(fig, bg, rect, d)
    problems = validate(fig, bg)
    save(fig, OUT, STEM)
    print(f"wrote {OUT}/{STEM}.{{pdf,svg,png}}")
    print("\n".join(["OUTSIDE ITS PANEL:"] + problems) if problems
          else "layout ok: every label inside its panel")


def build():
    use_paper_style()
    d = {}
    d["ff"], d["ff_starts"] = toy_feedforward(FF_SIZES)
    d["vecs"] = _ff_matrix_vectors(d["ff"], d["ff_starts"])
    d["fig2"] = fig2.load()
    build_composite(d)


if __name__ == "__main__":
    build()
