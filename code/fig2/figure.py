"""Figure 2 -- local alignment in a trained network, and what it needs to survive.

    a  the object: an MLP on MNIST, and the layer everything is measured in.
    b  each order, absent at initialisation and present after training -- two
       scatters, epoch 0 and the trained epoch, over its trajectory across
       training. It takes the whole right column.
    c  what has to stay intact. The shuffles, each drawn and each with its
       own result beside it.

The two matrices of second-order relations, G_in and G_out, are drawn by
``panel_gram`` from this figure's data; Fig. 1 imports it from here as its d.

Everything drawn here is measured by ``prepare.py`` (with ``graded.py``) and
read from ``processed/fig2/fig2.json``; this script only draws.

    python code/fig2/figure.py
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import matplotlib.patheffects as pe
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from style import (ACC_LIM, ACC_TICKS, ALIGN_LIM, ALIGN_TICKS,
                   SYM_FIRST, SYM_SECOND,
                   FS_SMALL, FS_TEXT, HAIRLINE, IN_C, INK,
                   LETTER_LINE, MUTED, OUT_C, PAD, PAPER, bare, canvas,
                   frame, inset, overlay, panel, sequential,
                   use_paper_style, validate)

MM = 1.0 / 25.4

#: Submission sizes, in millimetres. The figure is two 90 mm columns: a over
#: c on the left, and b down the whole right.
A_MM = (90.0, 28.0)
B_MM = (90.0, 100.0)
C_MM = (90.0, 72.0)

#: The composite is Nature's double column, 180 x 100 mm.
FIG_MM = (180.0, 100.0)
FIG_W, FIG_H = FIG_MM[0] / 25.4, FIG_MM[1] / 25.4
OUT = os.path.join(_ROOT, "figures", "main")
#: The submission filename. The composite is written as
#: ``figures/main/Fig2.{pdf,svg,png}``; the SCRIPT keeps its descriptive name,
#: because a file called ``Fig4.py`` says nothing about what is in it and
#: the figure order is the one thing about a manuscript that moves.
STEM = "Fig2"

#: Panel rectangles in the composite, in inches: ``(x, y, w, h)``, y from the
#: bottom. Read a, then b down the right, then c under a. Each panel keeps its
#: own 2 mm trim padding, so adjacent panels are separated by 4 mm of white and
#: no rule is needed between them.
def _rect(x_mm, y_mm, size_mm):
    return (x_mm * MM, y_mm * MM, size_mm[0] * MM, size_mm[1] * MM)


R_A = _rect(0.0, C_MM[1], A_MM)  # the network and the task
R_B = _rect(90.0, 0.0, B_MM)    # both orders, before and after training
R_C = _rect(0.0, 0.0, C_MM)     # what has to stay intact

# This figure uses four roles and no more, so that nothing here competes
# with a colour that means something else in another figure:
#
#   IN_C   the input side of a neuron  -- u_i, G_in, every incoming weight
#   OUT_C  the output side             -- v_i, G_out, every outgoing weight
#   INK    the network as measured     -- the starred cell, hidden 2, the
#          true value the shuffles (MUTED) are drawn against
#   MUTED  everything that is furniture, and every cloud of points
#
# In particular ACCENT is *not* used. It means plasticity and open questions
# in Fig. 1, and the first order is already told from the second by where it
# sits -- on the diagonal -- and by the words. A second meaning for the same
# hue would buy nothing and cost the reader the first one.

#: Ramps for the cartoon weight strips of panel c, one per side of a cell, and
#: for the two Gram matrices -- one hue each, so a matrix is one colour and
#: one meaning.
U_CMAP = sequential(IN_C)
V_CMAP = sequential(OUT_C)
SEQ_IN, SEQ_OUT = U_CMAP, V_CMAP


def load():
    """``processed/fig2/fig2.json``."""
    with open(os.path.join(_ROOT, "processed", "fig2", "fig2.json")) as fh:
        return json.load(fh)


# ------------------------------------------------------------------ panel a
#: Few units per column, so the network fits the header.
#: Each column is drawn as two halves with a vertical ellipsis between them, so
#: it reads as a sample of a larger layer rather than as the layer itself. Even
#: counts keep the gap at the column's centre.
LAYERS = [(6, "784", "input"), (6, "512", "hidden 1"),
          (4, "128", "hidden 2"), (4, "10", "output")]

#: The task as three samples and, past the output layer, their labels -- a
#: column of its own mirroring the images, not tags on the output units, which
#: would say each unit is one class.
A_CLASSES = (2, 5, 7)
A_SAMP = 0.19
#: From the input (output) column's units to the near edge of the samples
#: (labels), so the two columns sit beside the layers they belong to.
A_SAMP_GAP = 0.15

#: The four unit columns, and the vertical pitch within one.
A_XS = (0.68, 1.46, 2.24, 2.98)
A_PITCH = 0.100
A_NODE, A_STAR = 0.026, 0.032
#: The ellipsis in the empty middle slot: three dots this far apart.
A_DOT_SEP, A_DOT_MS = 0.024, 1.1


def _column_ys(n, cy):
    """``n`` units in ``n + 1`` slots about ``cy``, the middle slot left empty.

    Returns the units' heights, bottom to top, and the empty slot's height.
    """
    slots = cy + (np.arange(n + 1) - n / 2) * A_PITCH
    gap = n // 2
    return np.delete(slots, gap), slots[gap]
#: The two highlighted units of the measured layer, by index from the bottom:
#: i above, j below, as their rows sit in the Gram matrices. Their labels stand
#: ``A_LAB_DY`` outside each fan. Which column is measured comes from the data's
#: ``layer`` -- hidden 2 here, hidden 1 in Supplementary Figure 1.
A_PAIR = (3, 0)
A_LAB_DY = 0.10


def panel_a(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "a", "The network and the task")

    top = y0 + h - PAD
    bot = y0 + PAD
    # The layer names share the panel letter's line; the rule and its words
    # sit on the bottom edge. The units are centred in what is left.
    cy = (top - 0.25 + bot + 0.06) / 2

    # The task: three samples, centred on the network's midline.
    first = {}
    for dig in d["digits"]:
        first.setdefault(dig["label"], dig["px"])
    n_s = len(A_CLASSES)
    rows = cy + (np.arange(n_s)[::-1] - (n_s - 1) / 2) * (A_SAMP + 0.03)
    xl = x0 + A_XS[0] - A_SAMP_GAP - A_SAMP
    for c, yc in zip(A_CLASSES, rows):
        ax = inset(fig, xl, yc - A_SAMP / 2, A_SAMP, A_SAMP)
        ax.imshow(np.array(first[c]), cmap="gray_r", vmin=0, vmax=255,
                  interpolation="nearest")
        bare(ax)
        frame(ax, HAIRLINE, 0.5)

    # The network, one column of units per layer, each with the ellipsis that
    # says the drawn units are a sample of it.
    xs = [x0 + dx for dx in A_XS]
    pos = []
    for (n, size_lab, name), x in zip(LAYERS, xs):
        ys, y_gap = _column_ys(n, cy)
        pos.append([(x, y) for y in ys])
        bg.plot([x] * 3, y_gap + np.array([-1, 0, 1]) * A_DOT_SEP,
                linestyle="none", marker="o", markersize=A_DOT_MS,
                color=INK, markeredgewidth=0, zorder=4)
        bg.text(x, top, name, fontsize=FS_TEXT, color=MUTED,
                ha="center", va="top")
        bg.text(x, top - 0.115, size_lab, fontsize=FS_TEXT, color=MUTED,
                ha="center", va="top")

    for left, right in zip(pos, pos[1:]):
        for a in left:
            for b in right:
                bg.plot([a[0], b[0]], [a[1], b[1]], color=HAIRLINE, lw=0.25,
                        zorder=1)

    # Two units of the measured layer, i above j, each with its two identity
    # vectors -- the pair whose entries the Gram matrices mark.
    m = d.get("layer", 1) + 1           # its column: input is column 0
    stars = [pos[m][k] for k in A_PAIR]
    for star in stars:
        for b in pos[m - 1]:
            bg.plot([b[0], star[0]], [b[1], star[1]], color=IN_C, lw=0.6,
                    zorder=2)
        for b in pos[m + 1]:
            bg.plot([star[0], b[0]], [star[1], b[1]], color=OUT_C, lw=0.6,
                    zorder=2)

    for layer in pos:
        for p in layer:
            bg.add_patch(Circle(p, A_NODE, facecolor=PAPER, edgecolor=INK,
                                linewidth=0.5, zorder=4))
    for star, sub, dy in zip(stars, "ij", (1, -1)):
        bg.add_patch(Circle(star, A_STAR, facecolor=INK, edgecolor=INK,
                            linewidth=0.5, zorder=5))
        bg.text(star[0] - 0.33, star[1] + dy * A_LAB_DY, "$u_%s$" % sub,
                fontsize=FS_TEXT, color=IN_C, ha="center", va="center")
        bg.text(star[0] + 0.32, star[1] + dy * A_LAB_DY, "$v_%s$" % sub,
                fontsize=FS_TEXT, color=OUT_C, ha="center", va="center")

    # The labels, one per sample and in its row, boxed like the samples.
    xr = x0 + A_XS[-1] + A_SAMP_GAP
    for c, yc in zip(A_CLASSES, rows):
        bg.add_patch(Rectangle((xr, yc - A_SAMP / 2), A_SAMP, A_SAMP,
                               facecolor=PAPER, edgecolor=HAIRLINE,
                               linewidth=0.5, zorder=4))
        bg.text(xr + A_SAMP / 2, yc, str(c), fontsize=FS_TEXT, color=INK,
                ha="center", va="center", zorder=5)


# ------------------------------------------------------------------ the Gram matrices (Fig. 1d)
#: G_in and G_out, drawn by ``panel_gram``, which Fig. 1 imports and draws as
#: its d. Two matrices, and the gap between them (Fig. 1 passes its own). No
#: coloured frame: the label above each matrix already carries its colour,
#: and a box drawn round a matrix reads as part of the matrix.
B_SIZE, B_GAP = 1.0, 1.05
B_LAB_GAP, B_LAB_H = 0.03, 0.13

#: The two entries that get linked: one on the diagonal, one off it. Both are
#: chosen for being strong in *both* matrices -- the panel's claim is that the
#: two sides agree, so the illustrated pair should be a case of it -- and for
#: sitting in different rows, which is what separates the two links vertically.
#:
#: The two neurons of panel a: on the 20-neuron block, i is cell 9, the maximum
#: of both normalised diagonals, and j is 15, chosen for (15, 9) being strong
#: in both matrices (0.85 and 0.94 of the off-diagonal range) and six rows
#: below i, which keeps the two links apart. The
#: off-diagonal entry sits in row j, column i -- the column of the diagonal
#: entry -- so both boxes read as "neuron i", and the second one as "and j".
B_DIAG_CELL = 9
B_J_CELL = 15
B_OFF_CELL = (B_J_CELL, B_DIAG_CELL)

#: The link: a shallow S from one entry to its counterpart, and a box round
#: each end. It crosses matrix ink -- the same entry in both matrices is
#: always one matrix width apart, whichever entry is picked -- so both the
#: boxes and the curve are drawn with a paper-coloured halo and read as an
#: overlay rather than as part of either matrix.
#:
#: The first-order link is a single line and the second-order one a double
#: line, which is what each relation is: one number per neuron against one
#: number per neuron, and one number per *pair* against one number per pair.
#: A double line is drawn as two subpaths of a single path, so the halo is
#: stroked once for both and cannot land on top of either line.
B_LINK_LW, B_LINK_HALO = 0.9, 2.2
B_LINK_AMP = 0.085
B_DOUBLE_SEP = 0.013
#: The box round a marked entry stands *outside* it. A cell here is 4.4 pt
#: across, and an outline drawn on the cell boundary -- 0.8 pt of edge under a
#: 1.8 pt halo -- covered all but 1 pt of the cell, so the entry being pointed
#: at was the palest thing in the matrix. The box is a cell plus
#: ``B_BOX_PAD`` on each side, which puts the halo just clear of it.
B_BOX_LW, B_BOX_PAD, B_BOX_HALO = 0.8, 0.015, 1.8


def _cell_xy(mx, my, n, r, c, size=B_SIZE):
    """Centre of cell ``(r, c)`` in panel inches, for a matrix drawn by imshow.

    ``imshow`` puts column 0 at the left and row 0 at the *top*, so the row
    index runs the opposite way from the panel's y axis.
    """
    return (mx + (c + 0.5) / n * size,
            my + size - (r + 0.5) / n * size)


def _box_side(n, size=B_SIZE):
    return size / n + 2 * B_BOX_PAD


def _cell_box(bg, mx, my, n, r, c, size=B_SIZE):
    x, y = _cell_xy(mx, my, n, r, c, size)
    d = _box_side(n, size)
    bg.add_patch(Rectangle((x - d / 2, y - d / 2), d, d, facecolor="none",
                           edgecolor=INK, linewidth=B_BOX_LW, zorder=6,
                           path_effects=[pe.withStroke(
                               linewidth=B_BOX_LW + B_BOX_HALO,
                               foreground=PAPER)]))


def link(bg, p, q, n, double=False, amp=B_LINK_AMP, size=B_SIZE):
    """A shallow S from one matrix entry to the same entry in the other.

    It starts and ends at the edge of the box round each entry, not at the
    entry's centre: run to the centre and the curve's halo eats the near side
    of each box, which then reads as a bracket rather than as a cell.
    ``double`` draws it as two lines, for the relation that is over pairs.
    """
    gap = _box_side(n, size) / 2 + 0.010
    (x1, y1), (x2, y2) = p, q
    x1, x2 = x1 + gap, x2 - gap
    dx = x2 - x1
    offs = (-B_DOUBLE_SEP, B_DOUBLE_SEP) if double else (0.0,)
    verts, codes = [], []
    for o in offs:
        verts += [(x1, y1 + o), (x1 + 0.34 * dx, y1 + amp + o),
                  (x2 - 0.34 * dx, y2 - amp + o), (x2, y2 + o)]
        codes += [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
    bg.add_patch(PathPatch(Path(verts, codes), facecolor="none",
                           edgecolor=INK,
                           linewidth=B_LINK_LW - (0.15 if double else 0.0),
                           zorder=6, capstyle="round",
                           path_effects=[pe.withStroke(
                               linewidth=B_LINK_HALO, foreground=PAPER)]))


def panel_gram(fig, bg, rect, d, letter="c", size=B_SIZE, gap=B_GAP):
    """G_in and G_out side by side, the diagonal and one off-diagonal entry
    linked across. Fig. 1 calls this with its own letter, size and gap."""
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, letter, "Two matrices, two orders")

    # Each matrix as the methods define it (Eq. Similarity): the Gram of the
    # weights on its side. The kernel K_p, entry by entry, stays in Fig. 1c,
    # where two cells' vectors are compared; here the whole matrix is named.
    blocks = [(np.array(d["block"]["G_in"]), IN_C, SEQ_IN,
               r"$G_{in}=W_{in}W_{in}^{\top}$"),
              (np.array(d["block"]["G_out"]), OUT_C, SEQ_OUT,
               r"$G_{out}=W_{out}^{\top}W_{out}$")]
    n = d["block"]["n"]

    # The matrix labels share the panel letter's line: they are centred over
    # matrices whose nearest edge is 0.17 in clear of the letter, so nothing
    # collides, and giving the line back buys 0.20 in of height. In a 50 mm
    # panel that is the difference between a matrix capped at 1.45 in by the
    # height and one capped at 1.51 by the width, which is where it should be.
    top = y0 + h - PAD
    bot = y0 + PAD
    xl = x0 + PAD + ((w - 2 * PAD) - (2 * size + gap)) / 2
    # The label line is part of the block, so the block is centred, not the
    # matrices alone: centring the matrices left 9 mm of white below them
    # and 4 mm above the labels.
    my = (top + bot) / 2 - (size + B_LAB_GAP + B_LAB_H) / 2

    xs = []
    for k, (M, color, cmap, lab) in enumerate(blocks):
        mx = xl + k * (size + gap)
        xs.append(mx)
        ax = inset(fig, mx, my, size, size)
        # One hue per matrix, and the full range of that matrix mapped onto it:
        # ``vmin`` is its own minimum and ``vmax`` its own maximum, so nothing
        # is clipped. Both of those matter here. A *diverging* map would spend
        # a second colour on the negative entries -- 46% of the off-diagonal
        # in G_in -- and so a second meaning. And a percentile limit puts
        # every diagonal entry at or past the top of the scale, as though the
        # diagonal were all ones, when in fact it is ||u_i||^2 and it varies
        # by a factor of 1.6 across these neurons. It is the first-order
        # relation, so it has to be *seen* to vary.
        ax.imshow(M, cmap=cmap, vmin=float(M.min()), vmax=float(M.max()),
                  interpolation="nearest")
        # Nothing is drawn over the diagonal: it is the darkest run of cells
        # in the matrix and needs no marking, and the boxed entry says which
        # entries the first-order claim is about.
        #
        # The limits are pinned to the image. Anything drawn on this axes in
        # data coordinates past the image would expand the data limits, and
        # with imshow's aspect of 1 and an adjustable box matplotlib would
        # shrink the axes to keep cells square, moving every cell away from
        # where the code places it.
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(n - 0.5, -0.5)
        bare(ax)
        bg.text(mx + size / 2, my + size + B_LAB_GAP, lab,
                fontsize=FS_TEXT, color=color, ha="center", va="bottom")

    # The two claims, each drawn as a link between one entry and its
    # counterpart rather than as a mark floating in the gap: a pair of
    # diagonal entries, which is the first-order claim, and a pair of
    # off-diagonal entries, which is the second-order one. An arrow would say
    # one matrix produces the other, which is not the claim.
    #
    # On an overlay, not on ``bg``: a link runs from inside one inset to
    # inside another, and ``bg`` is painted under every inset no matter what
    # zorder its artists are given.
    ov = overlay(fig)
    for cell, dbl in (((B_DIAG_CELL, B_DIAG_CELL), False), (B_OFF_CELL, True)):
        for mx in xs:
            _cell_box(ov, mx, my, n, *cell, size=size)
        link(ov, _cell_xy(xs[0], my, n, *cell, size=size),
             _cell_xy(xs[1], my, n, *cell, size=size), n, double=dbl,
             size=size)

    # What each link is: the first order over neuron i, above its link, and
    # the second order over the pair (i, j), below its own.
    gx = xs[0] + size + gap / 2
    yi = _cell_xy(xs[0], my, n, B_DIAG_CELL, B_DIAG_CELL, size)[1]
    yj = _cell_xy(xs[0], my, n, *B_OFF_CELL, size=size)[1]
    bg.text(gx, yi + 0.06, "first order $r$\nneuron $i$", fontsize=FS_TEXT,
            color=INK, ha="center", va="bottom", linespacing=1.2)
    bg.text(gx, yj - 0.06, "second order $\\rho$\npair $i, j$", fontsize=FS_TEXT,
            color=INK, ha="center", va="top", linespacing=1.2)


# ------------------------------------------------------------------ panel b
#: ``(key at init, key when trained, x label, y label, heading)``
ORDERS = [("first_init", "first_trained", r"$\|u_i\|$", r"$\|v_i\|$",
           "first-order $r$"),
          ("scatter_init", "scatter_trained", "$G_{in}$", "$G_{out}$",
           "second-order $\\rho$")]

#: Twenty epochs, which is also how long the runs are: the task is over by
#: epoch 2 and the alignment by about 8. Every clock in the panel is the same
#: twenty and so is every checkpoint behind it, so the ``r`` printed in a
#: scatter is the value its own trajectory ends at by construction. Twenty
#: rather than ten also puts the turn in both curves inside the axis: first
#: order peaks near epoch 18 and second order near epoch 8, so the panel shows
#: the rise *and* the start of the decay.
C_EPOCHS = 20
C_XTICKS = (0, 10, 20)

#: Section geometry, in panel inches. Each order is one section: its two
#: scatters side by side, tagged above, with room under them for an x label,
#: and its trajectory under that across the width of both. The section's name
#: is set sideways in a column of its own down the left edge, ``C_LAB_W``
#: wide. The two sections share the panel's height equally:
#: ``C_SGAP + C_TAG + C_SC + C_XLAB + C_TRJ_GAP + C_TRJ_H + C_TRJ_XLAB`` is
#: 2.18 in each, out of 4.37 between the letter line and the bottom padding.
C_TAG, C_XLAB, C_SGAP = 0.11, 0.16, 0.04
C_LAB_W = 0.15
C_SC = 0.82                  # side of one scatter
C_TRJ_GAP = 0.08             # scatter x label to the trajectory's top
C_TRJ_H = 0.32
C_TRJ_XLAB = 0.26            # the trajectory's tick numbers and "epoch"
#: How far under a scatter its numbers and its axis label sit, sharing a line.
C_NUM_DROP = 0.03
#: Where a scatter's y label sits, as the distance in inches from the frame to
#: the *centre* of the rotated text.
#:
#: Left to place itself, matplotlib puts the label clear of the widest tick
#: number, which on the second-order epoch-0 box is "-0.02" and pushed the
#: label 6.2 mm out from the axis it names. It does not have to: the label is
#: centred on the axis and the two numbers sit near the ends, so the middle of
#: that column is empty and the label can move into it. Set from the frame
#: instead, every y label in the panel stands the same distance out whatever
#: its neighbours' numbers happen to be.
C_YLAB_X = 0.11

#: The trajectories draw the measured layer alone, whichever it is: its mean
#: in ink at ``C_MEAN_LW``, and every seed under it at ``C_SEED_A``.
C_MEAN_LW = 1.2
C_SEED_A = 0.20              # ten seeds, so faint
#: The scatters' left edges. The first clears the side-label column plus its
#: own y label and tick numbers; the second clears the first one's frame plus
#: its own tick numbers, with air to spare so the pair do not read as one
#: block. The trajectory runs from the first scatter's left edge to the
#: second's right, so the section's three axes line up at both ends.
C_SC_X, C_SC_DX = 0.68, 1.52
C_TRJ_X, C_TRJ_W = C_SC_X, C_SC_DX + C_SC


#: The widest tick label the panel has room for. Six glyphs is "-0.015", the
#: widest hidden 1 produces at epoch 0 (Supplementary Figure 1); hidden 2's
#: widest is "-0.02". Six fit in the 0.52 in between the two scatters with
#: room to spare, and seven would start to crowd the y label of the left one.
#: A run whose Gram entries are smaller than this one's would need the labels
#: written as a power of ten, named once per axis -- but only the left scatter
#: of a row carries the quantity name, so an exponent living in that name
#: would silently claim to cover the right scatter's numbers too, and those
#: are on a different scale. Better to fail loudly here.
C_NUM_MAX = 6


def _ticks(lo, hi, cover=0.6):
    """Two round numbers inside ``[lo, hi]``: the range, stated.

    Without numbers a reader could see that the cloud tightens but not over
    what values -- and the values are the point.
    Between epoch 0 and epoch 20 ``G_in`` runs from +/-0.04 to +/-3, an
    eighty-fold change of scale that two equally sized boxes hide completely.
    Sharing one range across a row would show it, but at the trained scale the
    epoch-0 cloud collapses to a dot, so each box keeps its own range and says
    what it is.

    Two ticks, not three: at this size a third label in the middle of a 19 mm
    axis touches its neighbours. ``cover`` is the fraction of the drawn range
    the pair has to span before a step is accepted. Without it the largest
    round step usually lands both ticks on the same value, and on a range that
    straddles zero it puts both of them on one side of it -- at epoch 20
    ``G_out`` spans -0.18 to +0.22 and a step of 0.2 would number it "0, 0.2",
    which reads as a range with no negative half.
    """
    span = hi - lo
    if not span > 0:
        return [], []
    top = int(math.floor(math.log10(span))) + 1
    for e in range(top, top - 6, -1):
        for m in (5, 2, 1):
            step = m * 10.0 ** e
            a = math.ceil(lo / step - 1e-9) * step
            b = math.floor(hi / step + 1e-9) * step
            if b > a and b - a >= cover * span:
                # One decimal count for both: "5.5" beside a bare "6" reads as
                # two different quantities.
                dp = max(_decimals(v) for v in (a, b))
                labs = ["%.*f" % (dp, v) for v in (a, b)]
                if max(len(t) for t in labs) > C_NUM_MAX:
                    raise ValueError(
                        "panel b: tick labels %s are wider than the %d glyphs "
                        "the layout reserves; see C_NUM_MAX" % (labs, C_NUM_MAX))
                return [a, b], labs
    return [], []


def _decimals(v, most=3):
    """How many decimals ``v`` needs written out, up to ``most``."""
    for d in range(most + 1):
        if abs(round(v, d) - v) < 1e-9:
            return d
    return most


def _scatter(fig, bg, x, y, s, xlab, ylab, show_y, tag, sym=SYM_SECOND,
             size=None):
    """One scatter, ``size`` inches square -- ``C_SC`` unless a caller asks."""
    sc = C_SC if size is None else size
    ax = inset(fig, x, y, sc, sc)
    n = len(s["x"])
    ax.scatter(s["x"], s["y"], s=1.4 if n < 500 else 0.6,
               color=MUTED, alpha=0.55 if n < 500 else 0.28,
               linewidths=0, rasterized=True)
    if "lim" in s:
        ax.set_xlim(*s["lim"][:2])
        ax.set_ylim(*s["lim"][2:])
        ax.axhline(0, color=HAIRLINE, lw=0.4)
        ax.axvline(0, color=HAIRLINE, lw=0.4)
    else:
        for v, setter in ((s["x"], ax.set_xlim), (s["y"], ax.set_ylim)):
            lo, hi = min(v), max(v)
            pad = 0.10 * (hi - lo)
            setter(lo - pad, hi + pad)
    frame(ax, INK, 0.5)
    # Both scatters in a row carry their own numbers: the ranges differ by up
    # to two orders of magnitude between epoch 0 and epoch 20, so the right
    # one cannot borrow the left one's. Only the left one repeats the
    # *quantity*, which is what ``show_y`` means.
    xpos, xnum = _ticks(*ax.get_xlim())
    ypos, ynum = _ticks(*ax.get_ylim())
    ax.set_xticks(xpos)
    ax.set_xticklabels([])          # set by hand below, on the label's line
    ax.set_yticks(ypos)
    ax.set_yticklabels(ynum)
    ax.tick_params(labelsize=FS_SMALL, pad=1.0, length=1.8, width=0.5,
                   colors=INK)
    # The x numbers share the line the x label is on, flush with the ends of
    # the frame. A row of tick numbers under each of the four scatters costs
    # 0.12 in of height, and the panel spends all of its height on the
    # scatters and the trajectories under them.
    # The y numbers can be ordinary tick labels because they cost width, and
    # width is what this panel has -- just enough of it.
    for frac, num, ha in zip((0.0, 1.0), xnum, ("left", "right")):
        bg.text(x + frac * sc, y - C_NUM_DROP, num, fontsize=FS_SMALL,
                color=INK, ha=ha, va="top")
    bg.text(x + sc / 2, y - C_NUM_DROP, xlab, fontsize=FS_TEXT, color=IN_C,
            ha="center", va="top")
    if show_y:
        ax.set_ylabel(ylab, fontsize=FS_TEXT, color=OUT_C)
        ax.yaxis.set_label_coords(-C_YLAB_X / sc, 0.5)
    ax.text(0.05, 0.94, "%s = %+.3f" % (sym, s["r"]), transform=ax.transAxes,
            fontsize=FS_TEXT, color=INK, ha="left", va="top")
    bg.text(x + sc / 2, y + sc + 0.03, tag, fontsize=FS_TEXT, color=INK,
            ha="center", va="bottom")


def _epoch_axis(ax):
    """The shared clock. Every piece of axis furniture here is black."""
    ax.set_xlim(0, C_EPOCHS)
    ax.set_xticks(list(C_XTICKS))
    ax.tick_params(labelsize=FS_SMALL, pad=1.2, colors=INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("epoch", fontsize=FS_TEXT, color=INK, labelpad=1.0)


def _trajectory(fig, bg, x, y, w, h, ep, curves, ylabel=SYM_FIRST):
    """Every seed, and the mean over them, on the same axes.

    Every seed is drawn, so the axes says how the mean was arrived at as well
    as what it is. The ten sit almost on top of each other, which is the
    finding: the spread in ``r`` between seeds is a fraction of the rise it is
    drawn against.

    Ten traces need to be faint or the bundle reads as one thick line with a
    dark core -- hence ``C_SEED_A``.
    """
    ax = inset(fig, x, y, w, h)
    a = np.asarray(curves, dtype=float)
    for row in a:
        ax.plot(ep, row, color=INK, lw=0.45, alpha=C_SEED_A, zorder=2)
    ax.plot(ep, a.mean(0), color=INK, lw=C_MEAN_LW, zorder=3)
    ax.axhline(0, color=HAIRLINE, lw=0.5)
    ax.set_ylim(*ALIGN_LIM)
    ax.set_yticks(list(ALIGN_TICKS))
    ax.set_yticklabels(["0", "0.5", "1"])
    _epoch_axis(ax)
    # Not pinned to the frame, unlike every other y label in this panel: the
    # trajectory's middle tick is 0.5 and sits exactly where a centred label
    # would go, so this one keeps matplotlib's placement clear of the numbers.
    ax.set_ylabel(ylabel, fontsize=FS_TEXT, color=INK, labelpad=1.0)
    return ax


def _side_label(bg, x, y, height, text, width=None):
    """A section's name, set sideways in the left margin of the panel."""
    bg.text(x + (C_LAB_W if width is None else width) / 2 - 0.02,
            y + height / 2, text, fontsize=FS_TEXT, color=INK, ha="center",
            va="center", rotation=90)


def panel_b(fig, bg, rect, d, letter="b"):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, letter, "Both orders, before and after training")
    left = x0 + PAD
    y = y0 + h - PAD - LETTER_LINE

    ep_tr = "epoch %d" % d.get("trained_epoch", C_EPOCHS)

    ep = np.array(d["epochs"], dtype=float)
    keep = ep <= C_EPOCHS
    ep = ep[keep]
    traj = [d["trajectories_first"], d["trajectories"]]
    for c, (k_init, k_trained, xlab, ylab, title) in enumerate(ORDERS):
        s_top = y - C_SGAP
        sc_y = s_top - C_TAG - C_SC
        trj_y = sc_y - C_XLAB - C_TRJ_GAP - C_TRJ_H
        bottom = trj_y - C_TRJ_XLAB
        _side_label(bg, left, bottom, s_top - bottom, title)
        for k, (key, tag) in enumerate(((k_init, "epoch 0"),
                                        (k_trained, ep_tr))):
            _scatter(fig, bg, x0 + C_SC_X + k * C_SC_DX, sc_y, d[key],
                     xlab, ylab, k == 0, tag,
                     sym=(SYM_FIRST if c == 0 else SYM_SECOND))
        pop = str(d.get("layer", 1))
        curves = np.asarray(traj[c][pop])[:, keep]
        #: One symbol per order, here and everywhere: ``r`` for the
        #: first-order reading over the 128 neurons, ``rho`` for the
        #: second-order one over the 8128 pairs. They are different statistics
        #: of different length and a single symbol for both would hide that.
        _trajectory(fig, bg, x0 + C_TRJ_X, trj_y, C_TRJ_W, C_TRJ_H, ep,
                    curves, ylabel=(SYM_FIRST if c == 0 else SYM_SECOND))
        y = bottom


# ------------------------------------------------------------------ panel c
#: ``(key, name, incoming order, outgoing order, mode, curve style)``. What
#: each manipulation does is caption text; the cartoon *is* the description.
#:
#: The order is a ladder. The cell permutation relabels whole cells and is the
#: control; the axon permutation, ``W_out -> W_out P^T``, moves each cell's
#: axon onto another cell's dendrite. The synapse permutation is not a linear
#: map on the axon space at all -- it moves individual entries anywhere in the
#: 10 x 128 block, so it destroys the axons rather than relabelling them, and
#: it is drawn in grey with its sibling, random pruning.
#:
#: The one-sided axon rotation (``W_out -> W_out Q_1^f``, graded along the
#: geodesic to a Haar-random rotation), which ``graded.py`` also measures, is
#: not drawn: at matched damage it falls on the axon permutation's curve, so
#: it carries no argument the permutation does not, and Figure 4 treats the
#: change of basis directly.
#:
#: Style is what separates curves that largely coincide, so each carries a
#: line pattern *and* a marker, and the marker sizes are nested -- square
#: outside, the triangles inside it, the circle inside those -- so points drawn
#: on the same spot are still told apart. The style is repeated as a swatch
#: beside its name, which makes the cartoons the legend.
SHUFFLES = [
    ("identity", "cell\npermutation", (2, 0, 1), (2, 0, 1), "perm",
     (INK, "-", 0.9, "o", 2.0)),
    ("sides", "axon\npermutation", (0, 1, 2), (2, 0, 1), "perm",
     (INK, (0, (3.0, 1.3)), 0.9, "s", 3.0)),
    ("synapse", "synapse\npermutation", (0, 1, 2), None, "pool",
     (MUTED, (0, (0.7, 1.2)), 1.1, "^", 2.2)),
    #: The synapse permutation's sibling, and drawn in its colour: the same
    #: synapses drawn from the same place, deleted instead of dealt back out.
    #: A long dash against a dot, a down triangle against an up one.
    ("prune", "random\npruning", (0, 1, 2), (0, 1, 2), "prune",
     (MUTED, (0, (5.0, 1.4)), 1.1, "v", 2.4)),
]

#: One cartoon cell: a strip of incoming weights ``D_INNER`` above a strip of
#: outgoing ones, both ``PIX_H`` tall and ``CELL_W`` wide, with ``CELL_GAP``
#: between one cell and the next.
CELL_W, PIX_H, CELL_GAP, D_INNER = 0.40, 0.100, 0.23, 0.115
D_NUM_DX = 0.045             # the cell number, to the left of its strip

#: The panel is a legend of the manipulations across the top -- cartoon, style
#: swatch and two-line name -- over the two measures side by side, each against
#: how much of the layer was changed. That is what makes the reduction
#: *gradual*: a box at full strength says the relation is gone, and a curve
#: says how it goes. Side by side rather than stacked is what fits the pair
#: into 60 mm of height, and the two share nothing but their x axis, so there
#: is no reason to align them vertically.
D_NAME_H, D_SWATCH = 0.30, 0.09
#: Where the key sits under the top of the panel: the line swatch, then the
#: two-line name, high enough that the names stand clear of the cartoons and
#: the key reads as a legend for the curves rather than a caption on the
#: cartoons.
D_SWATCH_DY, D_NAME_DY = 0.01, 0.06
D_PLOT_FURN = 0.37           # y label plus tick numbers, left of each axes
D_YLAB_DX = 0.06             # the y label's own column, inside D_PLOT_FURN
D_PLOT_GUTTER = 0.16
#: The x axis is the nominal strength ``f`` of each manipulation, as a
#: percentage -- the share of neurons (or synapses) shuffled or pruned -- so
#: every curve sits on the same nine x positions and 100% is "all of it" for
#: every manipulation.
D_XMAX, D_XTICKS = 100.0, (0, 50, 100)
D_XLABEL = "shuffled %"
D_TICK_OVER = 0.06
D_XLAB_H, D_CART_GAP = 0.25, 0.14
#: How far the legend (swatches, names, cartoons) is lifted above its slot.
#: The plots keep their place, so this is added to the gap above them.
D_LEG_UP = 0.07

#: Each measure's axis: the reference line the null sits on and how its
#: numbers are printed. ``r`` shares three decimals with panel b's scatters.
#: Accuracy is bounded, so its own reference is chance for ten classes rather
#: than zero.
#:
#: Both axes are built the same way, from the two levels that mean something
#: for *any* network of this kind, whatever it was trained on: the null the
#: curves fall to, and the measure's own maximum. Alignment runs from 0 to
#: **1**; accuracy from chance for ten classes, 10%, to **100**. Two plots side
#: by side with the same x axis are then on comparable vertical scales, and
#: the top tick is the ceiling.
#:
#: Stopping at the intact value instead would make the top of each plot look
#: like the ceiling, so a relation at +0.825 would read as saturated when it
#: is at 83% of what the measure can reach, and an accuracy of 97.93% would
#: read the same when it is at 98% of the way from chance to perfect. Those
#: are different distances and the axis should show that they are.
#:
#: The intact value is not a tick: on the accuracy axis 97.93 and 100 are 2.3%
#: of the height apart and their labels would collide. It is where every curve
#: starts, which the eye finds without a tick, and it is printed beside that
#: start instead.
D_MEASURES = [
    ("r", r"second-order $\rho$", ALIGN_LIM, ALIGN_TICKS, "%.3f"),
    ("acc", "test accuracy %", ACC_LIM, ACC_TICKS, "%.1f"),
]


def _strip(bg, x, y, values, cmap, vmax):
    """One weight vector as a row of shaded cells, drawn in inches on ``bg``."""
    n = len(values)
    dx = CELL_W / n
    for k, v in enumerate(values):
        bg.add_patch(Rectangle((x + k * dx, y), dx, PIX_H, linewidth=0.25,
                               edgecolor=PAPER, facecolor=cmap(v / vmax),
                               zorder=3))
    bg.add_patch(Rectangle((x, y), CELL_W, PIX_H, linewidth=0.4,
                           edgecolor=HAIRLINE, facecolor="none", zorder=4))


def _cells(bg, x, y, u, v, u_order, v_order, rng, mode="perm"):
    """Three cartoon cells stacked: incoming strip over outgoing strip, each.

    ``mode`` is what was done to them. ``perm`` reorders whole strips, ``pool``
    deals every outgoing weight out again, and ``prune`` empties a random share
    of the outgoing weights where they stand.

    ``prune`` needs no new drawing: a deleted synapse is a zero, the outgoing
    colour map runs from paper white, so it comes out as a blank cell inside
    the strip's frame. The cell keeps its own number, which is the contrast the
    column beside it is for -- the synapses that survive are still on the axon
    they were on.
    """
    umax = max(max(r) for r in u)
    vmax = max(max(r) for r in v)
    m = len(v[0])
    # One permutation of every outgoing weight, dealt back out: that is what
    # the synapse shuffle does, and it is not the same as re-drawing each cell
    # independently.
    pool = list(rng.permutation([w for r in v for w in r]))
    for k in range(len(u_order)):
        cy = y - k * CELL_GAP
        _strip(bg, x, cy + D_INNER, u[u_order[k]], U_CMAP, umax)
        # The stem that makes the two strips one cell, across the gap between
        # the two strips.
        bg.plot([x + CELL_W / 2] * 2, [cy + PIX_H, cy + D_INNER],
                color=INK, lw=0.5, zorder=2)
        out = (pool[k * m:(k + 1) * m] if v_order is None else v[v_order[k]])
        if mode == "prune":
            out = [0.0 if g else w
                   for w, g in zip(out, rng.random(len(out)) < 0.42)]
        _strip(bg, x, cy, out, V_CMAP, vmax)
        in_tag = str(u_order[k] + 1)
        out_tag = "?" if v_order is None else str(v_order[k] + 1)
        out_c = OUT_C if out_tag != in_tag else MUTED
        bg.text(x - D_NUM_DX, cy + PIX_H / 2, out_tag, fontsize=FS_SMALL,
                color=out_c, ha="right", va="center")
        bg.text(x - D_NUM_DX, cy + D_INNER + PIX_H / 2, in_tag,
                fontsize=FS_SMALL, color=MUTED, ha="right", va="center")


def _swatch(bg, cx, cy, col, ls, lw, mk, ms):
    """The curve's own style, beside its name: the line and one marker on it."""
    bg.plot([cx - D_SWATCH, cx + D_SWATCH], [cy] * 2, color=col, ls=ls, lw=lw,
            solid_capstyle="round")
    bg.plot([cx], [cy], marker=mk, markersize=ms, color=col,
            markerfacecolor=PAPER, markeredgewidth=0.5, linestyle="none")


def _graded(fig, bg, x, y, w, h, g, key, lim, ticks, fmt, xlabel):
    """One measure, every manipulation, against how much of the layer changed.

    The x axis is the nominal strength ``f`` as a percentage (see
    ``D_XLABEL``). The control moves ``W_out`` by *exactly* as much as the axon
    permutation, because it is the same column permutation, while staying
    flat. Same damage, no effect: that is the panel's claim. Random pruning is
    the strongest form of that test, because it is not a rearrangement at all:
    it removes synapses rather than moving them.

    Mean over draws with a band of one standard deviation in y; the intact
    network is where every curve starts.

    Each axis runs from the null up to the maximum itself -- 1 for a
    correlation, 100% for accuracy (``D_MEASURES``). So the two ticks on each
    axis are the two levels that mean something for any network of this kind,
    and the intact value is left to sit where it falls, which is the
    comparison the panel is for: this layer's relation is at 83% of what the
    measure can reach while its accuracy is at 98% of the way from chance to
    perfect.

    The y label is drawn on the background at a fixed offset rather than set on
    the axes, because matplotlib packs a y label outside its tick labels and
    the two here differ in width, which would be that much misalignment
    between two labels sitting side by side.
    """
    intact = g["intact"][key]
    lo, hi = lim
    base = lo
    ax = inset(fig, x, y, w, h)
    ax.axhline(base, color=HAIRLINE, lw=0.5, zorder=1)
    mean = {n: np.asarray(g[key][n]["mean"], float) for n, *_ in SHUFFLES}
    sd = {n: np.asarray(g[key][n]["sd"], float) for n, *_ in SHUFFLES}
    pct = 100.0 * np.asarray(g["f"], float)
    dmg = {n: pct for n, *_ in SHUFFLES}
    # Pruning every synapse leaves G_out constant, so its correlation at
    # f = 1 is undefined (0/0). It is drawn as 0 -- no alignment left -- which
    # is the value ``graded.py`` stores for it.
    # Two passes, ordered differently, because the two cues nest differently.
    # Lines: thickest first, so a thin dark curve on top of a thick pale one
    # stays visible -- the axon and synapse permutations fall along the *same*
    # path in ``r``, since the correlation counts how much of the pairing is
    # left and not how it was broken. Markers: *largest* first, because each
    # has a paper-white face, and a big face painted over a small marker would
    # erase it. Drawn large to small, three coincident points read as a square
    # holding a triangle holding a diamond.
    for name, _n, _u, _v, _m, (col, ls, lw, _mk, _ms) in sorted(
            SHUFFLES, key=lambda t: -t[5][2]):
        ax.fill_between(dmg[name], mean[name] - sd[name],
                        mean[name] + sd[name], color=col, alpha=0.12,
                        linewidth=0, zorder=2)
        ax.plot(dmg[name], mean[name], color=col, ls=ls, lw=lw, zorder=3,
                solid_capstyle="round")
    for name, _n, _u, _v, _m, (col, _ls, _lw, mk, ms) in sorted(
            SHUFFLES, key=lambda t: -t[5][4]):
        # ``clip_on`` off, or the marker at f = 1 is halved by the spine it
        # sits on.
        ax.plot(dmg[name], mean[name], linestyle="none", marker=mk,
                markersize=ms, color=col, markerfacecolor=PAPER,
                markeredgewidth=0.5, zorder=4, clip_on=False)
    ax.set_xlim(0, D_XMAX)
    ax.set_ylim(lo, hi)
    ax.set_xticks(list(D_XTICKS))
    ax.set_xticklabels(["%g" % t for t in D_XTICKS])
    ax.set_yticks(list(ticks))
    ax.set_yticklabels(["%g" % t for t in ticks])
    #: The intact value, printed beside the point every curve starts from
    #: rather than given a tick of its own -- on the accuracy axis it is 2.3%
    #: of the height from the ceiling and the two labels would collide.
    ax.annotate(fmt % intact, xy=(0.0, intact), xytext=(7.0, 2.5),
                textcoords="offset points", fontsize=FS_SMALL, color=INK,
                ha="left", va="bottom")
    ax.tick_params(labelsize=FS_SMALL, pad=1.2, colors=INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    bg.text(x - D_PLOT_FURN + D_YLAB_DX, y + h / 2, lab_of(key),
            fontsize=FS_TEXT, color=INK, ha="center", va="center", rotation=90)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS_TEXT, color=INK, labelpad=1.0)
    return ax


def lab_of(key):
    return next(lab for k, lab, *_ in D_MEASURES if k == key)


def panel_c(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "c", "What has to stay intact")

    u, v = d["strips"]["u"], d["strips"]["v"]
    rng = np.random.default_rng(2)
    g = d["graded"]

    top = y0 + h - PAD - LETTER_LINE
    cart_h = 2 * CELL_GAP + D_INNER + PIX_H
    plot_h = ((top - (y0 + PAD))
              - (D_NAME_H + cart_h + D_CART_GAP + D_XLAB_H))

    # The legend: one column per manipulation, its cartoon under its name.
    inner = w - 2 * PAD
    pitch = inner / len(SHUFFLES)
    ltop = top + D_LEG_UP
    cy0 = ltop - D_NAME_H - D_INNER - PIX_H
    for k, (key, name, u_order, v_order, mode, style) in enumerate(SHUFFLES):
        cx = x0 + PAD + (k + 0.5) * pitch
        _swatch(bg, cx, ltop - D_SWATCH_DY, *style)
        bg.text(cx, ltop - D_NAME_DY, name, fontsize=FS_TEXT, color=INK,
                ha="center", va="top", linespacing=1.35)
        _cells(bg, cx - CELL_W / 2, cy0, u, v, u_order, v_order, rng,
               mode=mode)

    # The two measures side by side, each with the manipulation axis under it.
    py = y0 + PAD + D_XLAB_H
    pw = (inner - 2 * D_PLOT_FURN - D_PLOT_GUTTER - D_TICK_OVER) / 2
    for i, (key, lab, lim, ticks, fmt) in enumerate(D_MEASURES):
        px = x0 + PAD + D_PLOT_FURN + i * (pw + D_PLOT_GUTTER + D_PLOT_FURN)
        _graded(fig, bg, px, py, pw, plot_h, g, key, lim, ticks, fmt, D_XLABEL)


# ------------------------------------------------------------------ assembly
SPEC = [("a", panel_a, R_A), ("b", panel_b, R_B), ("c", panel_c, R_C)]


#: A vector file still carries rasters -- every ``imshow``'d matrix and every
#: MNIST sample is an image, written at the *figure* dpi, which defaults to
#: 100. Passing dpi to the vector saves as well puts them at press resolution;
#: the trim size comes from ``figsize`` in inches and does not move.
RASTER_DPI = 600


def save(fig, folder, stem):
    os.makedirs(folder, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(folder, f"{stem}.{ext}"), dpi=RASTER_DPI)


def build_composite(d):
    fig, bg = canvas(FIG_W, FIG_H)
    for _, fn, rect in SPEC:
        fn(fig, bg, rect, d)
    # No flow arrows. Adjacent panels are 4 mm apart here -- 2 mm of trim
    # padding each -- and an arrow in 4 mm at this scale reads as a smudge.
    # The reading order is the ordinary one, across the header row and then
    # down each column, so nothing has to be drawn to establish it.
    problems = validate(fig, bg)
    save(fig, OUT, STEM)
    print(f"wrote {OUT}/{STEM}.{{pdf,svg,png}}")
    print("\n".join(["OUTSIDE ITS PANEL:"] + problems) if problems
          else "layout ok: every label inside its panel")


def build():
    use_paper_style()
    build_composite(load())


if __name__ == "__main__":
    build()
