"""Figure 3 -- the mechanism, and two experiments that take it apart.

Backpropagation is the mechanism (a). Both weight updates have the same shape:
one direction every cell shares, times one scalar that is the cell's own.

    forward     dv_i = -eta h_i delta_post       shared delta_post, own h_i
    backward    du_i = -eta delta_i h_pre        shared h_pre, own delta_i,
                delta_i = <v_i, delta_post> phi'_i

The asymmetry is in where each scalar comes from. The forward one is the cell's
activation, which its *incoming* weights set; the backward one is read off its
*outgoing* vector v_i. So each side sets the size of the other's step, and that
one rule makes both orders of alignment.

Panel a is that in two halves, side by side. On the left, **plasticity of one
neuron**: the rule drawn on a single cell, with the shared vectors as bars, the
two scalars as the arcs that fetch them from the far side, and each side's
update set immediately under the vector it changes. On the right, **correlated
update due to similarity**: what the same rule does to a *pair* of cells, which
is the whole reason the relations of Figure 2 exist. Every "similar" there is
between a pair -- similar u_i, u_j, not similar u_i -- because a statement
about one cell cannot be a statement about a relation.

Two experiments test that account rather than restate it. Random labels (b)
separate the mechanism from the task: alignment still builds, then decays as
the network memorises, so it is a property of learning a structured error, not
of fitting the data. The decay is dilution: memorising arbitrary labels writes
a high-dimensional, barely aligned change into the weights, and that change
grows to dominate them. Direct random feedback (c) replaces the backward pass with
fixed random matrices that broadcast the output error straight to each hidden
layer -- direct feedback alignment, written as a three-factor rule (random
e-prop: the broadcast signal, gated by postsynaptic threshold crossing and the
presynaptic rate). If the account is right the incoming weights should follow
``B`` instead, and they do.

Everything is read from ``processed/fig3/fig3.json``; this script only draws.

    python code/fig3/prepare.py      # once
    python code/fig3/figure.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from style import (ACC_LIM, ACC_TICKS, ALIGN_LIM, ALIGN_TICKS, ACCENT,
                   FS_SMALL, FS_TEXT, HAIRLINE, HUB, IN_C, INK, MUTED,
                   OUT_C, PAD, PAPER, canvas, inset, panel, text_width,
                   use_paper_style, validate)

MM = 1.0 / 25.4
LETTER_LINE = 0.20

#: Panel sizes at final print size, in millimetres. a is Nature's double
#: column; b and c are single-column and sit side by side under it, so the
#: figure is 180 x 131 mm -- inside Nature's 220 mm page height.
#: Panel a is a diagram and panels b and c are data: a's content is a fixed
#: drawing that does not get better with more room, while b stacks four axes
#: in its height and c puts a reading under its schematic. So a gets 51 mm,
#: about all the slack its drawing allows, and b and c 80 mm each.
A_MM = (180.0, 51.0)
B_MM = (90.0, 80.0)
C_MM = (90.0, 80.0)
FIG_MM = (180.0, 131.0)
FIG_W, FIG_H = FIG_MM[0] * MM, FIG_MM[1] * MM

OUT = os.path.join(_ROOT, "figures", "main")
#: The submission filename. The composite is written as
#: ``figures/Fig3.{pdf,svg,png}``; the SCRIPT keeps its descriptive name,
#: because a file called ``Fig4.py`` says nothing about what is in it and
#: the figure order is the one thing about a manuscript that moves.
STEM = "Fig3"

#: A vector file still carries rasters at the *figure* dpi, which defaults to
#: 100. Passing dpi to the vector saves puts them at press resolution; the trim
#: size comes from ``figsize`` in inches and does not move.
RASTER_DPI = 600


def _rect(x_mm, y_mm, size_mm):
    return (x_mm * MM, y_mm * MM, size_mm[0] * MM, size_mm[1] * MM)


R_A = _rect(0.0, B_MM[1], A_MM)       # the mechanism, both halves
R_B = _rect(0.0, 0.0, B_MM)      # random labels: two phases
R_C = _rect(90.0, 0.0, C_MM)     # random feedback


def load():
    with open(os.path.join(_ROOT, "processed", "fig3", "fig3.json")) as fh:
        return json.load(fh)


# ------------------------------------------------------------------ panel a
#: The two halves of a, side by side with a gutter between them. Each is
#: titled: the rule on one cell, then the rule on a pair. The gutter is the
#: only separation -- there is no rule drawn between them, because white space
#: is what a journal uses to separate things and a line here would read as a
#: box boundary.
A_GUTTER = 0.20
#: One title, centred over the cell and set bold; the pair half carries none.
A_TITLE = "Plasticity of a hidden neuron"
A_TITLE_DY = 0.16    # from the top label line to the title's baseline

TINT_IN, TINT_OUT = "#e9f0f7", "#fbecef"

#: The single cell, in inches relative to its own centre. ``ROW`` is the
#: half-spacing of the four synapse rows, so they sit at +-3 and +-1 ROW.
#: Everything here except the two widths is scaled by ``A_SCALE``: the panel's
#: width is fixed by the column, so a taller panel is spent on the cell's
#: vertical extent and on the soma-to-hub distance, which is what sets how far
#: the two arcs bulge -- scale the offsets without it and the arcs stay put
#: while the labels they point at walk away.
#: ``A_SCALE`` grows the cell itself, in both directions at once so the arbours
#: keep their aspect and the arcs -- whose bulge is set by the soma-to-hub
#: distance -- grow with them. It is capped by the *width*: the outermost ink
#: is the bar at ``A_BAR_DX`` plus the delta^out label beside it, and the half
#: panel is 1.68 in wide, so 1.18 is as far as the cell can go. That cap is why
#: a taller panel cannot simply be filled by a bigger drawing.
#:
#: ``A_LBL_SCALE`` then opens the label lines a little further than the drawing
#: grew, which is what turns the leftover height into framing rather than a gap
#: -- but only a little, or the labels float free of what they name.
A_SCALE, A_LBL_SCALE = 1.18, 1.45
A_ROW = 0.104 * A_SCALE
A_TIP_DX = 0.84 * A_SCALE   # dendrite and axon tips, from the soma
A_BAR_DX = 1.30 * A_SCALE   # the shared vectors, drawn as bars, further out
#: One line above the cell (h^pre, du_i, delta_i) and one below it (h_i, dv_i,
#: delta^post), each at the height of the scalar's arc. u_i and v_i are not
#: labelled: the arbours are the vectors.
A_LBL_DY = 0.45 * 1.35
A_SCA_DY = 0.45 * 1.35         # h_i, just below the soma
A_HUB_DX = 0.26 * A_SCALE   # trunk points, where both arcs start and end
A_SOMA_R = 0.075 * A_SCALE
A_UPD_DY = A_LBL_DY
#: Wide enough for h^pre and delta^post, on both the bar labels and the
#: updates that end in them.
A_UPD_IN = 0.12               # updates nudged inward, clear of delta_post
#: How far the cell's centre sits above the midpoint of the space it is given.
#: The labels are point-symmetric about the soma, so the offset is 0: the
#: dendrite's vector and its update sit above the cell, the axon's below it,
#: and each scalar sits against the arc that carries it.
A_INK_DY = 0.0


def motif(bg, cx, cy, color, fan_out):
    """Figure 1's divergent (shared source) or convergent (shared target) pair."""
    one, pair = (cx - 0.13, cy), [(cx + 0.13, cy + 0.045), (cx + 0.13, cy - 0.045)]
    if not fan_out:
        one, pair = (cx + 0.13, cy), [(cx - 0.13, cy + 0.045),
                                      (cx - 0.13, cy - 0.045)]
    for q in pair:
        bg.plot([one[0], q[0]], [one[1], q[1]], color=color, lw=0.6, zorder=4)
    for p, fc in [(one, HUB)] + [(q, PAPER) for q in pair]:
        bg.add_patch(Circle(p, 0.020, facecolor=fc, edgecolor=color,
                            linewidth=0.5, zorder=5))


def _tree(bg, hub, tips, color):
    """A dendritic or axonal arbour: one trunk point, four synapses."""
    for t in tips:
        bg.plot([hub[0], t[0]], [hub[1], t[1]], color=color, lw=0.7, zorder=3)
        bg.add_patch(FancyBboxPatch((t[0] - 0.026, t[1] - 0.026), 0.052, 0.052,
                                    boxstyle="round,pad=0,rounding_size=0.012",
                                    linewidth=0.5, edgecolor=color,
                                    facecolor=PAPER, zorder=5))


def _bars(bg, x_anchor, ys, vals, color, to_right):
    """The vector every synapse on that side is pushed along."""
    for y, v in zip(ys, vals):
        w = 0.06 + 0.16 * v
        x = x_anchor if to_right else x_anchor - w
        bg.add_patch(FancyBboxPatch((x, y - 0.022), w, 0.044,
                                    boxstyle="round,pad=0,rounding_size=0.01",
                                    linewidth=0, facecolor=color, alpha=0.75,
                                    zorder=4))


def plasticity(bg, cx, cy):
    """The rule itself, drawn on one cell.

    Both updates are rank one: a direction every cell shares -- ``h^pre`` at
    the dendrites, ``delta^post`` at the axon terminals -- times a scalar that is the
    cell's own. The drawing is about where each scalar comes from: the
    dendrite's is read off the axon, the axon's off the dendrite.

    The two updates are on the bottom line, each still under the vector it
    changes -- ``du_i`` under ``u_i``, ``dv_i`` under ``v_i`` -- so the reader
    does not have to carry a symbol across the panel to find out what happens
    to it, and the top line is left to the vectors alone.
    """
    ys = [cy + k * A_ROW for k in (3, 1, -1, -3)]
    d_tips = [(cx - A_TIP_DX, y) for y in ys]
    a_tips = [(cx + A_TIP_DX, y) for y in ys]
    d_hub, a_hub = (cx - A_HUB_DX, cy), (cx + A_HUB_DX, cy)

    for t in d_tips:
        bg.plot([cx - A_BAR_DX + 0.24, t[0]], [t[1], t[1]], color=HAIRLINE,
                lw=0.5, zorder=1)
    for t in a_tips:
        bg.plot([t[0], cx + A_BAR_DX - 0.24], [t[1], t[1]], color=HAIRLINE,
                lw=0.5, zorder=1)
    _tree(bg, d_hub, d_tips, IN_C)
    _tree(bg, a_hub, a_tips, OUT_C)
    bg.plot([d_hub[0], a_hub[0]], [cy, cy], color=INK, lw=0.9, zorder=3)
    bg.add_patch(Circle((cx, cy), A_SOMA_R, facecolor=PAPER, edgecolor=INK,
                        linewidth=0.9, zorder=6))

    rng = np.random.default_rng(3)
    _bars(bg, cx - A_BAR_DX, ys, rng.random(4), IN_C, True)
    _bars(bg, cx + A_BAR_DX, ys, rng.random(4), OUT_C, False)

    # The two scalars, each fetched from the other side of the cell.
    bg.add_patch(FancyArrowPatch((a_hub[0], cy + 0.02), (d_hub[0], cy + 0.02),
                                 arrowstyle="-|>", mutation_scale=6,
                                 linewidth=0.9, color=OUT_C, shrinkA=2,
                                 shrinkB=2, zorder=4,
                                 connectionstyle="arc3,rad=1.30"))
    bg.add_patch(FancyArrowPatch((d_hub[0], cy - 0.02), (a_hub[0], cy - 0.02),
                                 arrowstyle="-|>", mutation_scale=6,
                                 linewidth=0.9, color=IN_C, shrinkA=2,
                                 shrinkB=2, zorder=4,
                                 connectionstyle="arc3,rad=1.30"))

    # The input side above the cell -- h_pre, u_i and the update du_i just
    # over the dendrites -- and the output side below it, mirrored: v_i,
    # delta_post and dv_i just under the axons. Each scalar sits against the
    # arc that fetches it: delta_i over the red one, h_i under the blue one.
    # The shared vectors are named for the layers either side of the cell --
    # h^pre, the activity arriving at the dendrites, and delta^post, the error
    # arriving at the axon terminals -- rather than x and delta^out: the cell
    # is any hidden neuron, not one fed by the input and read by the output.
    for dx, dy, lab, colour in (
            (-A_BAR_DX + 0.10, A_LBL_DY, r"$h^{\mathrm{pre}}$", IN_C),
            (A_BAR_DX - 0.10, -A_LBL_DY, r"$\delta^{\mathrm{post}}$", OUT_C)):
        bg.text(cx + dx, cy + dy, lab, fontsize=FS_TEXT, color=colour,
                ha="center", va="center")
    bg.text(cx, cy + A_SCA_DY,
            #: The prime is U+2032 set inline: mathtext's ' raises a \\prime
            #: superscript that stands well clear of the phi.
            "$\\delta_i = \\langle v_i,\\,\\delta^{\\mathrm{post}}\\rangle"
            "\\,\\varphi\u2032_{\\!i}$",
            fontsize=FS_TEXT, color=OUT_C, ha="center", va="center")
    bg.text(cx, cy - A_SCA_DY,
            r"$h_i = \varphi(\langle u_i,\,h^{\mathrm{pre}}\rangle)$",
            fontsize=FS_TEXT, color=IN_C, ha="center", va="center")

    bg.text(cx - A_TIP_DX + A_UPD_IN, cy + A_UPD_DY,
            r"$\Delta u_i = -\eta\,\delta_i\,h^{\mathrm{pre}}$",
            fontsize=FS_TEXT, color=IN_C, ha="center", va="center")
    bg.text(cx + A_TIP_DX - A_UPD_IN, cy - A_UPD_DY,
            r"$\Delta v_i = -\eta\,h_i\,\delta^{\mathrm{post}}$",
            fontsize=FS_TEXT, color=OUT_C, ha="center", va="center")


#: The pair half: two Gram boxes with the loop between them. Inside each box
#: the equation and the motif are centred as one group -- they say the same
#: thing twice, in symbols and in a picture, and belong together rather than
#: pinned to opposite ends of a 3 in box.
A_BOX_H = 0.28
A_ARROW_DX = 0.14
A_EQ_GAP = 0.30          # between the equation and its motif
#: The gap between the two boxes, and how the two legs are laid out inside it.
#: Written out rather than folded into one number so that the clearance above
#: the first heading and below the last chain can be read off and kept equal:
#: A_LEG_TOP == A_BOX_GAP - (A_LEG_TOP + A_LEG_PITCH + A_CHAIN_DY), which is
#: asserted rather than left as a note: it is the one relation here that has to
#: hold, and a comment cannot notice when it stops holding.
A_LEG_TOP, A_LEG_PITCH, A_CHAIN_DY = 0.17, 0.40, 0.18
A_BOX_GAP = 2 * A_LEG_TOP + A_LEG_PITCH + A_CHAIN_DY
assert abs(A_LEG_TOP - (A_BOX_GAP - (A_LEG_TOP + A_LEG_PITCH + A_CHAIN_DY))) < 1e-9


def gram_box(bg, x, y, w, tint, color, eq, fan_out):
    bg.add_patch(FancyBboxPatch((x, y), w, A_BOX_H,
                                boxstyle="round,pad=0,rounding_size=0.03",
                                linewidth=0.6, edgecolor=color, facecolor=tint,
                                zorder=2))
    cx, cy = x + w / 2, y + A_BOX_H / 2
    bg.text(cx - A_EQ_GAP / 2, cy, eq, fontsize=FS_TEXT, color=INK, ha="right",
            va="center", zorder=6)
    motif(bg, cx + A_EQ_GAP / 2 + 0.13, cy, color, fan_out)


def pair_rule(bg, x, y, w, h):
    """What one rule does to a pair of cells: the loop, in two legs."""
    bx, bw = x + 0.05, w - 0.10
    block = 2 * A_BOX_H + A_BOX_GAP
    y_top = y + h - max(0.0, h - block) / 2
    top_y = y_top - A_BOX_H
    bot_y = y_top - block
    gram_box(bg, bx, top_y, bw, TINT_IN, IN_C,
             r"$G_{in}=W_{in}W_{in}^{\top}$", fan_out=True)
    gram_box(bg, bx, bot_y, bw, TINT_OUT, OUT_C,
             r"$G_{out}=W_{out}^{\top}W_{out}$", fan_out=False)

    for x_a, y_from, y_to, colour in (
            (x + A_ARROW_DX, top_y, bot_y + A_BOX_H, IN_C),
            (x + w - A_ARROW_DX, bot_y + A_BOX_H, top_y, OUT_C)):
        bg.add_patch(FancyArrowPatch((x_a, y_from), (x_a, y_to),
                                     arrowstyle="-|>", mutation_scale=7,
                                     linewidth=1.1, color=colour, zorder=3))

    cx = x + w / 2
    legs = ((IN_C, "Forward pass",
             r"similar $u_i, u_j$ $\Rightarrow$ similar $h_i, h_j$ "
             r"$\Rightarrow$ similar $\Delta v_i, \Delta v_j$"),
            (OUT_C, "Backward pass",
             r"similar $v_i, v_j$ $\Rightarrow$ similar $\delta_i, \delta_j$ "
             r"$\Rightarrow$ similar $\Delta u_i, \Delta u_j$"))
    y_leg = top_y - A_LEG_TOP
    for colour, head, chain in legs:
        bg.text(cx, y_leg, head, fontsize=FS_TEXT, color=colour, ha="center",
                va="center")
        bg.text(cx, y_leg - A_CHAIN_DY, chain, fontsize=FS_TEXT, color=INK,
                ha="center", va="center")
        y_leg -= A_LEG_PITCH


def panel_a(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "a", "The loop backprop closes")

    # The title is centred over the cell and set just above its top line of
    # labels, so it reads as the cell's own heading.
    top = y0 + h - PAD
    half = (w - 2 * PAD - A_GUTTER) / 2
    lefts = (x0 + PAD, x0 + PAD + half + A_GUTTER)
    y_lo, y_hi = y0 + PAD, top - LETTER_LINE
    cell_y = (y_lo + y_hi) / 2 + A_INK_DY
    bg.text(lefts[0] + half / 2, cell_y + A_LBL_DY + A_TITLE_DY, A_TITLE,
            fontsize=FS_TEXT, color=INK, ha="center", va="bottom",
            fontweight="bold")
    plasticity(bg, lefts[0] + half / 2, cell_y)
    pair_rule(bg, lefts[1], y_lo, half, y_hi - y_lo)


# ------------------------------------------------------------------ panel b
POP = "1"                          # hidden 2, the 128-unit layer Figure 2 uses
#: Geometry in panel inches. The three axes share one epoch axis; the left
#: column is the y label plus its tick numbers, the right one is where the
#: curves are named, at their own ends, so no legend box is needed.
#: ``B_RIGHT`` is set by the widest legend entry, "random labels", plus the
#: sample line, its gap, and the offset from the frame; ``validate`` checks
#: that the legends fit.
B_FURN, B_RIGHT = 0.50, 0.70
#: Training accuracy goes in the middle row, directly under the alignment it
#: qualifies, so that the peak and the accuracy at the peak are one vertical
#: read: the relation is at its strongest when only 25% of the random labels
#: have been fitted, and decays over the 91% the network goes on to memorise.
#: The figure prints that percentage from the data.
#: Without it the late phase is a band with no cause; with it the cause is the
#: memorisation itself.
#: A y label is set rotated, so its *length* has to fit inside its own row's
#: height -- 7 pt "alignment r" is 0.51 in long, which is why the tall row
#: keeps the long name and the two short rows get names that fit theirs.
B_TOP_H, B_GAP, B_ACC_H, B_BOT_H, B_XLAB = 0.62, 0.07, 0.52, 0.52, 0.24
#: The dimension row, between accuracy and norm: memorisation (the row above),
#: what it writes into the weights (this row), and how large that is (the row
#: below) -- the three things the late-phase fall of alignment is made of.
B_DIM_H = 0.50
#: With four rows stacked the binding constraint stops being the curves and
#: becomes the tick numbers: the bottom number of one row and the top number of
#: the next are both about 0.08 in tall and sit 0.06 in apart. So each row's
#: limits are padded past its outermost tick, and the gap is wide enough that
#: the two numbers clear each other. The right-hand curve names are placed from
#: these same limits, so they cannot drift from the curves they name.
#: ``r`` and ``acc`` come from ``style``, so every alignment axis and every
#: accuracy axis in the paper is the same axis. Only ``norm`` is this panel's
#: own, because a growth factor has no ceiling to speak of.
B_YLIM = {"r": ALIGN_LIM, "acc": ACC_LIM, "norm": (0.0, 21.8),
          "dim": (0.0, 92.0)}
#: Tick positions for the dimension row: hidden 2's change can span 128
#: directions, and under random labels it reaches 78.
B_DIM_TICKS = (0, 40, 80)


#: The early and late phases are each shaded in the colour of their own label,
#: across every row, so that the two spans and the two words are one thing
#: rather than a band and a caption that happen to line up.
#: The boundary itself is marked by a black dot in every row, on the curve that
#: row is about, which is what makes the rows one vertical read:
#: alignment peaks, accuracy is only 25%, and both norms are still near 3x.
#: The dots are black rather than the early phase's colour because they are not
#: part of the shading -- they are the measurement the shading is drawn around,
#: and one epoch read off the data is the only thing in the panel that is.
B_SHADE = 0.07
PH1_C, PH2_C = ACCENT, MUTED
#: The phase names go in a strip of their own above the top axes, not inside
#: it. Inside, they had to be held clear of the curves, and the early phase is
#: 14 of 100 epochs against a name 23 epochs wide, so it could neither be
#: centred in its span nor kept out of the late one. Above the axes there is
#: nothing for it to collide with, and the rule under each name gives the span
#: its exact extent, which the name itself cannot: the words say which phase,
#: the rules say where it ends, and the shading below carries it down through
#: every row.
#: The 0.15 in comes out of the top row, which is the only row with it to give.
B_PH_H, B_PH_RULE, B_PH_GAP = 0.15, 0.014, 0.036
#: Two legends, in the right margin: the top row's names the two label
#: conditions, solid and dashed, which every row below draws the same way; the
#: bottom row's names only what is new there, the two colours. A legend on every
#: row would repeat the same two entries four times.
#: Set at ``FS_SMALL``: at ``FS_TEXT`` "random labels" alone is 0.62 in and the
#: sample line and its gap add 0.17 more, which does not fit beside a 2.0 in
#: plot in a 90 mm panel.
B_LEG_FS = FS_SMALL
#: The two label conditions, keyed the same way in every row that draws them.
B_RND = ("random labels", INK, "-", 1.1)
B_TRU = ("true labels", MUTED, (0, (2.2, 1.6)), 1.1)
#: Every curve in panel b carries a band of 1 s.d. over the five seeds, in the
#: curve's own colour: darker than the phase shading it sits on, so the two
#: never read as one another.
B_BAND = 0.22


def _band(ax, x, mean, sd, colour, alpha=B_BAND):
    """Mean +/- 1 s.d. over seeds, under its curve. ``None`` leaves a gap."""
    m, e = (np.array(v, dtype=float) for v in (mean, sd))
    ax.fill_between(x, m - e, m + e, color=colour, alpha=alpha, linewidth=0,
                    zorder=2)
B_LEG_KW = dict(frameon=False, handlelength=1.2, handletextpad=0.45,
                labelspacing=0.34, borderpad=0.0, borderaxespad=0.0,
                alignment="left")


def _legend(ax, entries, y=0.5, loc="center left"):
    """Name a row's curves in the margin to its right.

    ``entries`` are ``(label, colour, linestyle, linewidth)``; the handles are
    built here rather than taken from the plotted artists so that a legend can
    name a convention two rows share without that row having to plot it.
    """
    handles = [Line2D([], [], color=c, ls=ls, lw=lw) for _, c, ls, lw in entries]
    leg = ax.legend(handles, [e[0] for e in entries], loc=loc,
                    bbox_to_anchor=(1.02, y), fontsize=B_LEG_FS, **B_LEG_KW)
    for t, e in zip(leg.get_texts(), entries):
        t.set_color(e[1])
    leg.set_zorder(6)
    return leg


def _epochs(ax, ep, last):
    ax.set_xlim(0, ep[-1])
    ax.tick_params(labelsize=FS_SMALL, pad=1.2, colors=INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if last:
        ax.set_xlabel("epoch", fontsize=FS_TEXT, color=INK, labelpad=1.0)
    else:
        ax.set_xticklabels([])


def panel_b(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "b", "Random labels reveal two phases")

    pk = d["rndlab_peak"][POP]
    ep = np.array(d["epochs"])
    top = y0 + h - PAD - LETTER_LINE
    px = x0 + PAD + B_FURN
    pw = (w - 2 * PAD) - B_FURN - B_RIGHT
    bg.text(px + pw / 2, y0 + h - PAD, B_TITLE, fontsize=FS_TEXT,
            fontweight="bold", color=INK, ha="center", va="top")
    y_top = top - B_PH_H - B_TOP_H
    y_acc = y_top - B_GAP - B_ACC_H
    y_dim = y_acc - B_GAP - B_DIM_H
    y_bot = y_dim - B_GAP - B_BOT_H

    def phases(a):
        for x_from, x_to, colour in ((0, pk["epoch"], PH1_C),
                                     (pk["epoch"], ep[-1], PH2_C)):
            a.axvspan(x_from, x_to, color=colour, alpha=B_SHADE, linewidth=0)

    def boundary(a, ys):
        """The value the row takes where the two phases meet, in black."""
        a.scatter([pk["epoch"]] * len(ys), ys, s=13, color=INK, zorder=6,
                  linewidths=0)

    ax = inset(fig, px, y_top, pw, B_TOP_H)
    phases(ax)
    for lab, ls, colour in (("rndlab", "-", INK),
                            ("origin", (0, (2.2, 1.6)), MUTED)):
        _band(ax, ep, d["alignment"][lab][POP]["combined"],
              d["alignment_sd"][lab][POP], colour)
        ax.plot(ep, d["alignment"][lab][POP]["combined"], color=colour,
                lw=1.1, ls=ls, zorder=4)
    boundary(ax, [pk["peak"]])
    _legend(ax, [B_RND, B_TRU])
    #: The strip above the axes: each phase's exact span as a rule along the
    #: top of the plot, with its name over it. The name is anchored at the
    #: *outer* end of its own span rather than centred on it, because "early
    #: phase" is wider than the early phase is; the rule under it is what
    #: states the extent, so the name only has to say which of the two it is.
    y_rule = y_top + B_TOP_H + B_PH_RULE
    for a, b, ha, name, colour in ((0.0, pk["epoch"], "left", "early phase",
                                    PH1_C),
                                   (pk["epoch"], ep[-1], "right", "late phase",
                                    PH2_C)):
        xa, xb = (px + pw * v / ep[-1] for v in (a, b))
        bg.plot([xa, xb], [y_rule] * 2, color=colour, lw=1.6,
                solid_capstyle="butt", zorder=3)
        bg.text(xa if ha == "left" else xb, y_rule + B_PH_GAP, name,
                fontsize=FS_TEXT, color=colour, ha=ha, va="baseline")
    ax.set_ylim(*B_YLIM["r"])
    ax.set_yticks(list(ALIGN_TICKS))
    ax.set_ylabel("second-order $\\rho$", fontsize=FS_TEXT, color=INK,
                  labelpad=1.5, linespacing=1.15)
    _epochs(ax, ep, last=False)

    #: The accuracy row keeps the panel's grammar exactly: solid for the
    #: random-label run, dashed for the true-label one. The true-label curve is
    #: a flat line along the top, and that flatness is the point -- its
    #: alignment trace is not a story about fitting progress, because there was
    #: none left to make after epoch 3.
    ae = np.array(d["acc_epochs"])
    axa = inset(fig, px, y_acc, pw, B_ACC_H)
    phases(axa)
    for lab, ls, colour in (("rndlab", "-", INK),
                            ("origin", (0, (2.2, 1.6)), MUTED)):
        _band(axa, ae, d["accuracy"][lab]["train"],
              d["accuracy_sd"][lab]["train"], colour)
        axa.plot(ae, d["accuracy"][lab]["train"], color=colour, lw=1.0, ls=ls)
    at_peak = float(np.interp(pk["epoch"], ae, d["accuracy"]["rndlab"]["train"]))
    boundary(axa, [at_peak])
    #: Set to the left of the dot, where the early phase's curve runs well
    #: below it.
    axa.annotate("%.0f%%" % at_peak, (pk["epoch"] - 3, at_peak),
                 fontsize=FS_SMALL, color=INK, ha="right", va="center")
    axa.set_ylim(*B_YLIM["acc"])
    axa.set_yticks(list(ACC_TICKS))
    axa.set_ylabel("train acc, %", fontsize=FS_TEXT, color=INK, labelpad=1.5)
    _epochs(axa, ep, last=False)

    #: The effective dimension of everything learning has written into the
    #: incoming weights, ``W_in(t) - W_in(0)`` (``prepare.change_dimension``).
    #: Under random labels it holds at about 35-40 through the early phase and
    #: then doubles while the alignment falls: memorising arbitrary labels
    #: spreads the change over many new directions, and those late changes are
    #: barely aligned, so they dilute the aligned structure the early phase
    #: built. True labels stay low-dimensional. Epoch 0 has no change and is
    #: left off the curve.
    axd = inset(fig, px, y_dim, pw, B_DIM_H)
    phases(axd)
    for lab, ls, colour in (("rndlab", "-", INK),
                            ("origin", (0, (2.2, 1.6)), MUTED)):
        cd = d["change_dim"][lab][POP]
        _band(axd, ep, cd["mean"], cd["sd"], colour)
        axd.plot(ep, np.array(cd["mean"], dtype=float),
                 color=colour, lw=1.0, ls=ls)
    dim_r = np.array(d["change_dim"]["rndlab"][POP]["mean"], dtype=float)
    boundary(axd, [float(np.interp(pk["epoch"], ep[1:], dim_r[1:]))])
    axd.set_ylim(*B_YLIM["dim"])
    axd.set_yticks(list(B_DIM_TICKS))
    axd.set_ylabel("dim. of\n$\\Delta W_{in}$", fontsize=FS_TEXT, color=INK,
                   labelpad=1.5, linespacing=1.15)
    _epochs(axd, ep, last=False)

    ax2 = inset(fig, px, y_bot, pw, B_BOT_H)
    phases(ax2)
    for lab, ls in (("rndlab", "-"), ("origin", (0, (2.2, 1.6)))):
        for key, colour in (("u", IN_C), ("v", OUT_C)):
            _band(ax2, ep, d["norms"][lab][POP][key],
                  d["norms"][lab][POP][key + "_sd"], colour,
                  alpha=B_BAND if lab == "rndlab" else B_BAND / 2)
            ax2.plot(ep, d["norms"][lab][POP][key], color=colour, lw=1.0,
                     ls=ls, alpha=1.0 if lab == "rndlab" else 0.5)
    nr = d["norms"]["rndlab"][POP]
    #: Both random-label curves are marked, because the row's reading at the
    #: boundary is that *neither* norm has grown yet: the alignment peaks while
    #: |u| and |v| are near 3x, and the tenfold growth is all in the late phase.
    boundary(ax2, [float(np.interp(pk["epoch"], ep, nr[k])) for k in ("u", "v")])
    #: Colour is the only thing this row says that the top row's legend has
    #: not; the faded dashed curves follow that legend's solid/dashed key.
    _legend(ax2, [(r"$\|u_i\|$", IN_C, "-", 1.0),
                  (r"$\|v_i\|$", OUT_C, "-", 1.0)])
    ax2.set_ylim(*B_YLIM["norm"])
    #: The multiple of the initial norm moves into the tick labels, because a
    #: third row leaves this one 0.35 in and "norm,  × init" is 0.51 in long.
    ax2.set_yticks([1, 10, 20])
    ax2.set_yticklabels([r"1$\times$", r"10$\times$", r"20$\times$"])
    ax2.set_ylabel("norm", fontsize=FS_TEXT, color=INK, labelpad=1.5)
    _epochs(ax2, ep, last=True)


# ------------------------------------------------------------------ panel c
#: The network as four blocks. Names go *inside* the blocks: the layer widths
#: are Figure 2a's business, and at 90 mm a second row of labels above the
#: blocks costs more than it says.
#:
#: The rule drawn is **direct random feedback** (DFA; random e-prop as a
#: three-factor rule) rather than feedback alignment: at ``h_2`` the two rules
#: are the same update through a different random draw, and DFA is the one
#: whose error reaches every layer straight from the output, which is what a
#: broadcast modulatory signal does. The backward matrices are
#: therefore not drawn parallel to the forward ones -- they are not the same
#: connections read backwards -- but as arcs fanning out of ``y``, one per
#: hidden layer, each ending under the layer it steers.
LAYERS = (("$x$", 0.26), ("$h_1$", 0.24), ("$h_2$", 0.20), ("$y$", 0.16))
C_BLK_W, C_PITCH = 0.30, 0.70
C_HOT = ("$h_1$", "$h_2$")   # the layers panel c's plot reads, shaded grey
#: The two arcs, as (hidden layer, where it leaves y relative to y's centre,
#: bend, label offset from the arc's lowest point). The bend is matplotlib's
#: ``arc3`` rad -- negative bends down for an arrow drawn right to left -- and
#: a quadratic arc sags ``|rad| * chord / 2`` and leaves at slope ``2 |rad|``.
#: ``B_2``'s label sits *inside* its short arc, in the gap under ``W_3``; there
#: is no room for it below, where the long arc to ``h_1`` passes. That short
#: arc bends harder than the long one, so leaving y at the same point the two
#: crossed; it leaves from y's left and the long one from its right, and they
#: fan apart instead. ``B_1``'s label hangs under its own arc.
C_ARCS = ((2, -0.08, -0.45, +0.10), (1, +0.06, -0.35, -0.135))
C_ARR_LAB = 0.125        # W_k above its arrow, B_k below its own arc
C_ROW_NAME = 0.30        # "forward pass", above the block line
C_BACK_NAME = 0.20       # "backward pass", under the deepest arc's label
#: Panel titles, bold, on the letter line and centred over the panel's
#: content: what each experiment is a control *for* is the first thing to read.
B_TITLE = "random label control"
C_TITLE = "random feedback control"
#: How far below the block line the long arc bottoms out: from the line to the
#: mean of its two ends' bottoms, plus its sag over two pitches.
C_ARC_LOW = ((LAYERS[1][1] + LAYERS[3][1]) / 4
             + abs(C_ARCS[1][2]) * (2 * C_PITCH + C_ARCS[1][1]) / 2)
#: One diagram, of one rule, in two colours:
#:
#:     forward   W_k     blue   -- the chain the network computes with
#:     backward  B_k     red    -- the fixed random matrices the output
#:                                 error is broadcast through, one per
#:                                 hidden layer, instead of the chain of W^T
#:
#: Those are panel a's colours for the same two words: its right half names the
#: forward pass in IN_C and the backward pass in OUT_C.
#:
#: Backprop has no backward lane of its own: it would draw nothing that is not
#: already implied -- it *is* the forward matrix, transposed. It keeps its
#: place in the panel as the black reading in the plot, which is where the
#: comparison actually happens; the diagram is of direct random feedback alone.
FWD_C = IN_C
FB_C = OUT_C
#: The three readings, their colours, how each is named in the legend, and a
#: small offset within its row. The offset is not decoration: under backprop
#: the two Gram readings coincide by construction, and two filled dots on one
#: spot are one dot.
#:
#: The colours are the diagram's, and that is the point of them: ``G_out``
#: is built from the forward matrices, which the diagram draws blue, and
#: ``G_B`` from the feedback matrices, which it draws red. So the blue dot
#: asks whether a layer's inputs follow the chain it computes with and the red
#: dot whether they follow the matrices its error arrives through, and each
#: question is asked in the colour of the arrows it is about. Black is
#: backprop, the case with no diagram because under it the two questions are
#: one question.
#: ``r_q`` and ``r_q_fb``: the quadratic readings, the form every figure in
#: the paper reports.
#: Every reading is ``rho(G_in, X)``, so ``G_in`` is named once in the caption
#: and the legend carries only what each dot compares it *against*: the arm
#: and the target Gram.
#:
#: The fifth field is the marker. ``relu|eprop-deriv`` is direct random
#: feedback written as a three-factor rule (lib/eprop.py): the output error
#: sent straight to each hidden population through its own fixed random B,
#: gated by whether the postsynaptic cell is above threshold (phi' for ReLU)
#: times the presynaptic rate. Feedback alignment's arm is also in fig3.json
#: but is not drawn.
#:
#: One line of the plot per rule, in the legend's order. The non-backprop
#: rule's two readings share a line: they sit far enough apart along x
#: (about 0.57 against 0.72) not to need an offset of their own.
#: The dy field is in lines above the population's hairline: 1 for
#: backprop, 0 for DFA.
C_MARKS = ((("relu|backprop", "r_q", INK,
             r"backprop: $G_{out}$", 1, "o")),
           (("relu|eprop-deriv", "r_q", FWD_C,
             r"DFA: $G_{out}$", 0, "o")),
           (("relu|eprop-deriv", "r_q_fb", FB_C,
             r"DFA: $G_B$", 0, "o")))
#: One legend row per rule.
C_LEG_N = len({m[0] for m in C_MARKS})
#: Both hidden populations, one row each, in the diagram's left-to-right order
#: read top to bottom, each named at its left. Under direct feedback ``h_1``
#: is the layer that separates most (+0.69 against G_B, +0.26 against G_out),
#: because its error arrives through B_1 alone and nothing asks W_2 to turn
#: towards B_1.
C_POPS = (("1", "$h_1$"), ("2", "$h_2$"))
C_XLAB_H, C_TOP_GAP = 0.26, 0.06
C_MID_GAP = 0.13        # between the diagram and the legend under it
#: The legend sits above the plot, one row per arm: beside the plot it would
#: push the reading into the left two thirds of the panel; above it, it costs
#: height instead, and a row of dots needs very little.
C_LEG_SW, C_LEG_GAP, C_LEG_FS = 0.09, 0.10, FS_SMALL
C_LEG_ROW, C_LEG_PITCH = 0.115, 0.55  # legend row height; G_out to G_B
C_LEG_COLON = 0.08                    # from the colon to the first dot
C_PLOT_FRAC = 0.72                    # the reading's width, of the panel's
#: The plot's y axis is in inches, so these are distances on the page. Each
#: population has a hairline with DFA's two dots on it and backprop's one
#: ``C_BP_DY`` above it -- backprop's two readings coincide by construction, so
#: it needs a line of its own -- and the hairlines are ``C_ROW_DY`` apart.
#: The pads hold the error caps (3 pt) inside the axes.
C_BP_DY, C_ROW_DY = 0.13, 0.30
C_PAD_TOP, C_PAD_BOT = 0.07, 0.09
C_PLOT_H = C_PAD_BOT + C_ROW_DY + C_BP_DY + C_PAD_TOP
C_ROW_LAB = 0.06          # from the axis' left end to the layer's name
#: The diagram's own height, which is what is left over for the plot: its
#: title, two row names, the deeper of the two backward arcs with its label,
#: and an allowance for the ink of the outermost line.
C_DIAG_H = (C_ROW_NAME + C_ARC_LOW + C_ARR_LAB + C_BACK_NAME + 0.05)


def layer_stack(bg, cx, cy):
    """One network under direct random feedback: the forward chain in blue,
    and the fixed random matrices the output error is broadcast through in red.

    Each hidden layer gets its own arc straight out of ``y``: ``B_1`` ends
    under ``h_1`` and steers ``W_1``, ``B_2`` ends under ``h_2`` and steers
    ``W_2``. The arcs share their origin because the error they carry is one
    signal, sent to every layer at once; nothing passes through the layer in
    between, which is the difference from feedback alignment's chain.

    Backprop is the chained picture with each ``B`` replaced by a ``W^{\top}``,
    so it needs no drawing of its own; it appears in the plot below as the
    black reading.
    """
    n = len(LAYERS)
    x0 = cx - ((n - 1) * C_PITCH + C_BLK_W) / 2
    xs = [x0 + k * C_PITCH for k in range(n)]
    centres = [x + C_BLK_W / 2 for x in xs]
    bottoms = [cy - hh / 2 for _, hh in LAYERS]
    for x, (name, hh) in zip(xs, LAYERS):
        # The layer the plot measures is shaded grey.
        hot = name in C_HOT
        bg.add_patch(FancyBboxPatch((x, cy - hh / 2), C_BLK_W, hh,
                                    boxstyle="round,pad=0,rounding_size=0.03",
                                    linewidth=0.7, edgecolor=INK,
                                    facecolor=HAIRLINE if hot else PAPER,
                                    zorder=4))
        bg.text(x + C_BLK_W / 2, cy, name, fontsize=FS_TEXT, color=INK,
                ha="center", va="center", zorder=5)

    for k in range(n - 1):
        a, b = xs[k] + C_BLK_W, xs[k + 1]
        mid = (a + b) / 2
        # Forward, on the block line, left to right.
        bg.add_patch(FancyArrowPatch((a, cy), (b, cy), arrowstyle="-|>",
                                     mutation_scale=6, linewidth=0.9,
                                     color=FWD_C, shrinkA=0, shrinkB=0,
                                     zorder=3))
        bg.text(mid, cy + C_ARR_LAB, "$W_%d$" % (k + 1), fontsize=FS_TEXT,
                color=FWD_C, ha="center", va="center")

    # The backward matrices: one arc per hidden layer, out of the bottom of y
    # and into the bottom of the layer it steers. Dashed, because the error is
    # not the signal. Each label is placed against its arc's lowest point.
    low = cy
    for k, src_dx, rad, lab_dy in C_ARCS:
        src = (centres[-1] + src_dx, bottoms[-1])
        dst = (centres[k], bottoms[k])
        bg.add_patch(FancyArrowPatch(src, dst, arrowstyle="-|>",
                                     connectionstyle=f"arc3,rad={rad}",
                                     mutation_scale=6, linewidth=0.9,
                                     color=FB_C, shrinkA=0, shrinkB=0,
                                     linestyle=(0, (2.2, 1.6)), zorder=3))
        sag = abs(rad) * (src[0] - dst[0]) / 2
        bottom = (src[1] + dst[1]) / 2 - sag
        bg.text((src[0] + dst[0]) / 2, bottom + lab_dy, "$B_%d$" % k,
                fontsize=FS_TEXT, color=FB_C, ha="center", va="center")
        low = min(low, bottom)

    bg.text(cx, cy + C_ROW_NAME, "forward pass", fontsize=FS_TEXT,
            color=FWD_C, ha="center", va="center")
    bg.text(cx, low - C_ARR_LAB - C_BACK_NAME, "backward pass",
            fontsize=FS_TEXT, color=FB_C, ha="center", va="center")
    return low - C_ARR_LAB - C_BACK_NAME


def panel_c(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "c", "Random feedback moves the target")
    bg.text(x0 + w / 2, y0 + h - PAD, C_TITLE, fontsize=FS_TEXT,
            fontweight="bold", color=INK, ha="center", va="top")

    top = y0 + h - PAD - LETTER_LINE
    inner = w - 2 * PAD
    cx = x0 + w / 2

    # The diagram fills the top of the panel; the reading fills the bottom.
    # The budget is written out rather than left to chance:
    # C_TOP_GAP + C_DIAG_H + C_PLOT_H + C_XLAB_H.
    # Compact: the diagram sits ``C_MID_GAP`` above the reading's legend
    # rather than hanging from the top of the panel, so the two read as one
    # block and whatever height is spare stays above it.
    d_top = (y0 + PAD + C_XLAB_H + C_PLOT_H + C_LEG_GAP + C_LEG_N * C_LEG_ROW
             + C_MID_GAP + C_DIAG_H)
    assert d_top <= top - C_TOP_GAP, "panel c overflows"
    # Whatever height the compact block leaves over is split between the
    # white under the diagram and the spacing of the reading's two rows, and
    # the diagram is hung from the top. Left above the block, all of it would
    # collect under the letter and the panel would read as starting a third of
    # the way down.
    spare = (top - C_TOP_GAP) - d_top
    row_dy = C_ROW_DY + spare / 2
    plot_h = C_PAD_BOT + row_dy + C_BP_DY + C_PAD_TOP
    d_top = top - C_TOP_GAP
    layer_stack(bg, cx, d_top - C_ROW_NAME)

    # The plot runs the full inner width, with its legend stacked above it.
    # Whatever the diagram, the legend and the x label do not use is the
    # plot's, so the budget cannot silently overflow: it is subtraction, not
    # four numbers that have to be kept adding up by hand.
    leg_h = C_LEG_N * C_LEG_ROW
    py = y0 + PAD + C_XLAB_H
    # The reading is narrower than the panel and centred in it.
    pw = C_PLOT_FRAC * inner
    px = x0 + PAD + (inner - pw) / 2
    # What is left between the diagram and the legend. Negative means the
    # panel has overflowed, which `validate` cannot catch because everything
    # would still be inside the panel, just on top of the diagram.
    slack = (top - C_TOP_GAP - C_DIAG_H) - (py + plot_h + C_LEG_GAP + leg_h)
    assert slack > 0, "panel c overflows by %.3f in" % -slack
    # The reading is lifted to sit ``C_MID_GAP`` under the diagram, so the two
    # read as one block; the rest of the slack goes under the x label.
    py += max(slack - C_MID_GAP, 0.0)
    ax = inset(fig, px, py, pw, plot_h)
    for i, (pop, pop_name) in enumerate(C_POPS):
        # Top row first; y is in inches above the axis' bottom.
        base = C_PAD_BOT + (len(C_POPS) - 1 - i) * row_dy
        #: Each hairline runs the full width of the axis: a rule that stops
        #: short of its own axis reads as a range. The layer's name sits just
        #: left of it, outside the axis, where the plot's margin has room.
        ax.plot(list(ALIGN_LIM), [base, base], color=HAIRLINE, lw=0.5,
                zorder=1)
        ax.text(ALIGN_LIM[0] - C_ROW_LAB * (ALIGN_LIM[1] - ALIGN_LIM[0]) / pw,
                base + C_BP_DY / 2, pop_name, fontsize=FS_TEXT, color=INK,
                ha="right", va="center", clip_on=False)
        _row(ax, d, pop, base)
    ax.set_xlim(*ALIGN_LIM)
    ax.set_ylim(0, plot_h)
    ax.set_yticks([])
    ax.set_xticks(list(ALIGN_TICKS))
    ax.tick_params(labelsize=FS_SMALL, pad=1.2, colors=INK)
    ax.set_xlabel(r"second-order $\rho$", fontsize=FS_TEXT, color=INK,
                  labelpad=1.0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    _legend_c(fig, bg, px, py, pw, leg_h, plot_h)


def _row(ax, d, pop, base):
    """One population's readings: backprop above its hairline, DFA on it."""
    for arm, key, colour, _, dy, marker in C_MARKS:
        #: Mean over the ten seeds, with 1 s.d. over the same ten, so the
        #: dots cannot be mistaken for single runs.
        #: The bars are not decoration here: backprop's quadratic reading
        #: varies by 0.006 and random feedback's reading against `G_B` by
        #: 0.036, because `B` is a different random matrix in every run --
        #: so the two arms are not equally repeatable.
        v = d["feedback"][arm]["pops"][pop][key]
        sd = d["feedback"][arm].get("sd", {}).get(pop, {}).get(key)
        y = base + dy * C_BP_DY
        #: Capped, and the caps are what make the bar readable. A plain bar is
        #: drawn along the axis, so its length is the s.d. in axis units: 0.006
        #: for backprop is 2.9 pt against a 4.2 pt marker, which puts the bar
        #: entirely inside its own dot. The caps run *across* the axis, so they show outside
        #: the marker however narrow the bar is; only their separation carries
        #: the number, and that separation is to scale.
        ax.errorbar([v], [y], xerr=[sd or 0.0], fmt=marker, ms=4.2,
                    color=colour, ecolor=colour, elinewidth=0.9,
                    capsize=3.0, capthick=0.8, zorder=4)


def _legend_c(fig, bg, px, py, pw, leg_h, plot_h=C_PLOT_H):
    #: One row per arm: backprop's single reading, then DFA's two, each named
    #: by the Gram it is compared against. The arm names form a column, and
    #: the dots a column after it.
    rows = {}
    for _, _, colour, name, _, marker in C_MARKS:
        arm, gram = name.split(": ")
        rows.setdefault(arm, []).append((colour, gram, marker))
    # Centred over the plot, and aligned on the colons: the arm names end
    # in one column and the dots start just after it.
    name_w = max(text_width(fig, arm + ":", C_LEG_FS) for arm in rows)
    last_w = max(text_width(fig, g, C_LEG_FS) for e in rows.values()
                 for _, g, _ in e)
    n_max = max(len(e) for e in rows.values())
    block = (name_w + C_LEG_COLON + (n_max - 1) * C_LEG_PITCH + C_LEG_SW
             + 0.04 + last_w)
    colon_x = px + (pw - block) / 2 + name_w
    for k, (arm, entries) in enumerate(rows.items()):
        ly = py + plot_h + C_LEG_GAP + leg_h - (k + 0.5) * C_LEG_ROW
        bg.text(colon_x, ly, arm + ":", fontsize=C_LEG_FS, color=INK,
                ha="right", va="center")
        for e, (colour, gram, marker) in enumerate(entries):
            lx = colon_x + C_LEG_COLON + e * C_LEG_PITCH
            mx = lx + C_LEG_SW / 2
            bg.add_patch(Circle((mx, ly), 0.022, zorder=4, linewidth=0.8,
                                facecolor=colour, edgecolor=colour))
            bg.text(lx + C_LEG_SW + 0.04, ly, gram, fontsize=C_LEG_FS,
                    color=INK, ha="left", va="center")


# ------------------------------------------------------------------ assembly
SPEC = (("a", panel_a, R_A), ("b", panel_b, R_B), ("c", panel_c, R_C))


def save(fig, folder, stem):
    os.makedirs(folder, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(folder, f"{stem}.{ext}"), dpi=RASTER_DPI)


def build_composite(d):
    fig, bg = canvas(FIG_W, FIG_H)
    for _, fn, rect in SPEC:
        fn(fig, bg, rect, d)
    # No flow arrows: adjacent panels are 4 mm apart here, 2 mm of trim padding
    # each, and an arrow in 4 mm at this scale reads as a smudge.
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
