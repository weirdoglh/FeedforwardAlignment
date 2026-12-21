"""A grid of alignment scatters: rows of readings, columns of moments in training.

Shared by Supplementary Figures 2, 3 and 4: rows of first- or second-order
clouds, one column per moment in training or per basis. Every box
is Figure 2's own scatter (``fig2.figure._scatter``), drawn larger, so a cloud
here and a cloud there are the same drawing at a different size.
"""

from __future__ import annotations

from fig2 import figure as F
import numpy as np

from style import (ALIGN_LIM, ALIGN_TICKS, FS_SMALL, FS_TEXT, HAIRLINE, INK,
                   LETTER_LINE, PAD, inset, panel)

#: Geometry in inches. ``SC`` is the side of one box; ``DX`` the pitch of the
#: columns, which leaves room for each box's own y tick numbers between it and
#: its left neighbour. ``FURN`` is the first box's y label and numbers, between
#: the side-label column and the grid. ``ROW_GAP`` separates the rows.
SC, DX, FURN, ROW_GAP = 1.15, 1.85, 0.42, 0.16
#: The panel title's column, left of the row labels: its centre's distance
#: from the row-label column's left edge.
TITLE_DX = 0.30
#: The optional trajectory column, right of the last box: its width (a clock of
#: 100 epochs wants more than a box's side), and the gap before it, which holds
#: its y numbers and symbol. Seeds are drawn as in Figure 2's trajectories,
#: fainter for being five.
TRAJ_W, TRAJ_GAP, TRAJ_SEED_A = 1.15, 0.44, 0.30


def row_height(sc=SC):
    """One row: the tag line over the boxes, the boxes, the x label line."""
    return F.C_TAG + sc + F.C_XLAB


def panel_height(n_rows, sc=SC):
    """The height a panel of ``n_rows`` rows needs, padding included."""
    return (2 * PAD + LETTER_LINE
            + n_rows * row_height(sc) + (n_rows - 1) * ROW_GAP)


def _trajectory(fig, bg, x, y, w, h, tr, sym, tag):
    """Every seed's alignment over training, their mean, and dots at the
    columns' epochs on the mean. Numbers and label as the boxes set theirs."""
    ax = inset(fig, x, y, w, h)
    ep = np.asarray(tr["epochs"], dtype=float)
    a = np.asarray(tr["seeds"], dtype=float)
    for row in a:
        ax.plot(ep, row, color=INK, lw=0.45, alpha=TRAJ_SEED_A, zorder=2)
    m = a.mean(0)
    ax.plot(ep, m, color=INK, lw=1.1, zorder=3)
    ax.scatter(tr["marks"], np.interp(tr["marks"], ep, m), s=10, color=INK,
               linewidths=0, zorder=4, clip_on=False)
    ax.axhline(0, color=HAIRLINE, lw=0.4)
    ax.set_xlim(0, ep[-1])
    ax.set_ylim(*ALIGN_LIM)
    ax.set_yticks(list(ALIGN_TICKS))
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xticks([0, ep[-1] / 2, ep[-1]])
    ax.set_xticklabels([])
    ax.tick_params(labelsize=FS_SMALL, pad=1.0, length=1.8, width=0.5,
                   colors=INK)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.5)
    ax.set_ylabel(sym, fontsize=FS_TEXT, color=INK, labelpad=1.0)
    for frac, num, ha in ((0.0, "0", "left"), (1.0, "%d" % ep[-1], "right")):
        bg.text(x + frac * w, y - F.C_NUM_DROP, num, fontsize=FS_SMALL,
                color=INK, ha=ha, va="top")
    bg.text(x + w / 2, y - F.C_NUM_DROP, "epoch", fontsize=FS_TEXT,
            color=INK, ha="center", va="top")
    bg.text(x + w / 2, y + h + 0.03, tag, fontsize=FS_TEXT, color=INK,
            ha="center", va="bottom")


def scatter_grid(fig, bg, rect, letter, tags, rows, sc=SC, dx=DX,
                 title=None, traj=None, traj_tag=None):
    """One panel: ``rows`` of scatters, one column per entry of ``tags``.

    ``title`` is set bold and sideways in a column left of the row labels,
    centred on the whole block: it names what every row of the panel is of,
    so it sits outside the row labels rather than over the columns.

    ``rows`` are ``(side label, [cloud per column], x label, y label, symbol)``,
    a cloud being the dict ``fig2.prepare.scatter`` or ``scatter_first``
    returns. The block is centred across the panel and in its height under the
    letter line. Only the first box of a row carries the y label, as in
    Figure 2.

    ``traj``, one entry per row, adds a column on the right: that row's
    alignment over training, ``{"epochs", "seeds" (seed x epoch), "marks"
    (the columns' epochs)}``, under the heading ``traj_tag``.
    """
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, letter)
    top = y0 + h - PAD - (LETTER_LINE if letter else 0.0)
    n = len(tags)
    block_w = F.C_LAB_W + FURN + (n - 1) * dx + sc
    if traj:
        block_w += TRAJ_GAP + TRAJ_W
    x_lab = x0 + (w - block_w) / 2
    x_sc = x_lab + F.C_LAB_W + FURN
    rh = row_height(sc)
    block_h = len(rows) * rh + (len(rows) - 1) * ROW_GAP
    y = top - ((top - (y0 + PAD)) - block_h) / 2
    if title:
        bg.text(x_lab - TITLE_DX, y - block_h / 2, title, fontsize=FS_TEXT,
                fontweight="bold", color=INK, ha="center", va="center",
                rotation=90)
    for r, (side, clouds, xlab, ylab, sym) in enumerate(rows):
        sc_y = y - F.C_TAG - sc
        F._side_label(bg, x_lab, sc_y - F.C_XLAB, rh, side)
        for k, (cloud, tag) in enumerate(zip(clouds, tags)):
            F._scatter(fig, bg, x_sc + k * dx, sc_y, cloud, xlab, ylab,
                       k == 0, tag, sym=sym, size=sc)
        if traj:
            _trajectory(fig, bg, x_sc + (n - 1) * dx + sc + TRAJ_GAP, sc_y,
                        TRAJ_W, sc, traj[r], sym, traj_tag)
        y = sc_y - F.C_XLAB - ROW_GAP
