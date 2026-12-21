"""Figure 5 -- what sets the amount of local alignment.

Asked of one 512x128 ReLU layer at epoch 20, ten seeds unless a panel says
otherwise:

    a   how densely the layer is wired to the layer below, and how big that
        layer is relative to itself. The first costs 0.72 of rho and the
        second 0.34, and neither costs the task anything.
    b   heavy tails on either side of the layer, which the alignment survives,
        and the size of the initialisation, which costs it outright.
    c   a channel is a neuron: the same reading in ImageNet ResNet-50.

Panel a plots quantities that are set rather than measured -- see
``prepare_a.py`` for why.

Each panel is prepared on its own, so any one can be rebuilt without the
others' runs; a panel whose data is missing is named and skipped.

    python code/fig5/prepare_a.py      # panel a
    python code/fig5/prepare_b.py      # panel b
    python code/fig5/prepare_c.py      # panel c
    python code/fig5/figure.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from style import (ACC_LIM, ACC_TICKS, ALIGN_LIM, ALIGN_LIM_NEG,
                   ALIGN_TICKS, SYM_SECOND,
                   FS_SMALL, FS_TEXT, HAIRLINE, IN_C, INK, MUTED,
                   OUT_C, PAPER, PAD, canvas, inset, panel, text_width,
                   use_paper_style, validate)

MM = 1.0 / 25.4
LETTER_LINE = 0.20

#: Three columns across Nature's double column, 180 x 92 mm.
A_MM, B_MM, C_MM = (55.8, 92.0), (57.9, 92.0), (66.3, 92.0)
FIG_MM = (180.0, 92.0)
FIG_W, FIG_H = FIG_MM[0] * MM, FIG_MM[1] * MM

OUT = os.path.join(_ROOT, "figures", "main")
#: The submission filename. The composite is written as
#: ``figures/Fig5.{pdf,svg,png}``; the SCRIPT keeps its descriptive name,
#: because a file called ``Fig4.py`` says nothing about what is in it and
#: the figure order is the one thing about a manuscript that moves.
STEM = "Fig5"

#: A vector file still carries rasters at the *figure* dpi, which defaults to
#: 100; the scatter cells and the colour bars are rasters.
RASTER_DPI = 600


def _rect(x_mm, y_mm, size_mm):
    return (x_mm * MM, y_mm * MM, size_mm[0] * MM, size_mm[1] * MM)


R_A = _rect(0.0, 0.0, A_MM)        # it tracks occupancy        (a)
R_B = _rect(55.8, 0.0, B_MM)       # heavy tails do not break it (b)
R_C = _rect(113.7, 0.0, C_MM)      # and a channel is a neuron   (c)

#: The three activations' colours and names, drawn by Figure 4, which
#: imports them. Chosen for *lightness* as well as hue, so the three are
#: still three in greyscale, and from hues that stay apart under deuteranopia.
ACT_C = {"identity": "#7b3294", "sigmoid": "#0072b2", "relu": "#009e73"}
ACT_N = {"identity": "linear", "sigmoid": "sigmoid", "relu": "ReLU"}


def load():
    """One file per panel, each prepared on its own, merged into one dict.

    ``fig5a.json`` is the density and size sweeps, ``fig5b.json`` the three
    disturbance sweeps and ``fig5c.json`` the ResNet readings, each straight
    off the checkpoints or the conv summaries. Any one of them alone is enough
    to draw its panel, so the keys are namespaced per file and ``build`` names
    the panels it cannot draw rather than failing on them.
    """
    d = {}
    base = os.path.join(_ROOT, "processed", "fig5")
    for name in ("fig5a.json", "fig5b.json", "fig5c.json"):
        path = os.path.join(base, name)
        if os.path.exists(path):
            with open(path) as fh:
                d.update(json.load(fh))
    if not d:
        raise FileNotFoundError(
            f"no fig5*.json in {base}\n"
            "  python code/fig5/prepare_a.py     # panel a\n"
            "  python code/fig5/prepare_b.py     # panel b\n"
            "  python code/fig5/prepare_c.py     # panel c")
    return d


def tidy(ax, xlabel=None, ylabel=None, colour=INK, size=FS_TEXT):
    """Axis furniture. Black by default -- grey furniture on a 60 mm panel
    reads as faded rather than as subordinate.

    ``size`` exists for one reason: mathtext sets a subscript at 0.75 of its
    base, so a label like ``PR_conn/h`` at 6 pt emits 4.5 pt glyphs, under
    Nature's 5 pt floor. Any label with a subscript in it is passed FS_TEXT,
    where the subscript lands at 5.25.
    """
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS_SMALL, pad=1.2, length=2, colors=colour)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(colour)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=size, color=colour, labelpad=1.0)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=size, color=colour, labelpad=1.5)


def stack(top, heights):
    """Bottom edges for a column of plots, each entry (height, gap below)."""
    y, out = top, []
    for h, gap in heights:
        y -= h
        out.append(y)
        y -= gap
    return out


# ------------------------------------------------------------------ shared
#: The three activations in the order the key lists them, and the glyph window
#: and local-alignment axis that Figure 4 (``fig4/figure.py``) draws them on.
LEGEND_ACTS = ("identity", "relu", "sigmoid")
GLYPH_LIM = (-2.5, 2.5)
ORBIT_XLIM, ORBIT_XTICKS = (-1.05, 1.05), (-1, 0, 1)
#: Solid is the alignment, dashed the accuracy of the same networks.
ACC_LS = (0, (2.2, 1.6))
#: The one y label for the local alignment, carried by the top plot of each
#: column only; the plots under it share its axis and its meaning.
RHO_LABEL = r"second-order $\rho$"


def _act_curve(name, x):
    """The activation itself, for the key's glyphs."""
    if name == "identity":
        return x
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    raise KeyError(name)


def _glyph(bg, x, y, size, act, colour):
    """A thumbnail of one activation, as the key's symbol.

    Each is scaled to its own range rather than to a shared one. A symbol is
    read by its *shape* -- a diagonal, a hinge, an S -- and on a shared window
    sigmoid spans 0.08 to 0.92 of a five-unit axis, which at an eighth of an
    inch is a flat stroke and tells the reader nothing.
    """
    lo, hi = GLYPH_LIM
    xs = np.linspace(lo, hi, 80)
    ys = _act_curve(act, xs)
    span = max(float(ys.max() - ys.min()), 1e-12)
    bg.plot(x + (xs - lo) / (hi - lo) * size,
            y + (ys - ys.min()) / span * size,
            color=colour, lw=0.9, zorder=4, solid_capstyle="round")


# ------------------------------------------------------------------ panel a
#: Two plots, one layer. Every point is the **second** hidden layer of a
#: trained ReLU network -- the one the ten-unit classifier reads, which is
#: where the readout is tight enough for anything to happen. The first hidden
#: layer is not drawn: across the readout sweep its ``rho`` moves 0.046, so it
#: would add a flat line to both plots and halve the ink available to the
#: series that moves.
#:
#: Each plot puts a *dimensionless* quantity on x, so the two ask the same
#: kind of question of the two things that can be varied around a layer:
#:
#:     top     connection density, M / 512 -- how many of the first hidden
#:             layer's units each unit of the measured layer listens to, at a
#:             fixed 512 x 128 shape. This is a mask on the alignment's own
#:             ``W_pre``, so the density is a property of the very matrix
#:             whose Gram is being correlated.
#:     bottom  N1 / N2 -- how big the layer that feeds it is relative to
#:             itself, at a fixed in-degree.
#:
#: The bottom plot draws **both** size sweeps, which is what makes it a test
#: rather than a curve: the readout sweep reaches a given ratio by changing
#: N2 and the input sweep by changing N1, so if the ratio were what mattered
#: the two would lie on one curve. They do not, and where they cross is the
#: one network they share.
A_FURN, A_RIGHT = 0.30, 0.10
A_SC_H, A_XLAB, A_ACC_H = 0.78, 0.24, 0.22
#: The accuracy strip keeps its own window. See ``_sweep_plot`` for why
#: this is the paper's one exception to ``ACC_LIM``.
A_ACC_XLIM, A_ACC_XTICKS = (95.0, 100.0), (95, 100)
A_GAP_IN, A_GAP_BLOCK = 0.06, 0.12
#: All black: blue and red belong to panel c's input and output side. The
#: two width sweeps are told apart by line style and marker -- N1 swept
#: solid with circles, N2 swept dashed with squares.
A_LS_IN, A_LS_OUT = "-", (0, (3.0, 1.6))


def spearman(x, y):
    """Rank correlation and its two-sided p, from ``scipy.stats.spearmanr``.

    Each point is one network (the mean over its seeds), so the test asks
    whether the alignment ranks with the swept quantity across networks.
    """
    from scipy.stats import spearmanr
    r, p = spearmanr(x, y)
    return float(r), float(p)


def _r_s(ax, x, y):
    """``r_s`` and its p, in the plot's lower right corner."""
    r, p = spearman(x, y)
    e = int(np.floor(np.log10(p)))
    m = p / 10.0 ** e
    ptxt = (r"$p = %d \times 10^{%d}$" % (round(m), e) if round(m) < 10
            else r"$p = 10^{%d}$" % (e + 1))
    #: Three decimals where two would round to 1, which would read as a
    #: perfect rank order.
    rtxt = "$r_s = %+.2f$" % r if round(abs(r), 2) < 1 else "$r_s = %+.3f$" % r
    for yy, txt in ((0.24, rtxt), (0.10, ptxt)):
        ax.text(0.97, yy, txt, transform=ax.transAxes, fontsize=FS_TEXT,
                color=INK, ha="right", va="center")


def _acc_strip(fig, px, pw, y, rows):
    """Train and test accuracy of the same networks, on a windowed axis.

    Its x axis is accuracy, not the swept quantity: the question it answers is
    whether the networks were fitting at all across the sweep, and a range read
    straight off the axis answers that faster than a second curve would.
    """
    ax = inset(fig, px, y, pw, A_ACC_H)
    for k, key in enumerate(("train_acc", "test_acc")):
        yy = 1 - k
        vals = [r[key] for r in rows]
        ax.plot([0, 100], [yy, yy], color=HAIRLINE, lw=0.5, zorder=1)
        #: Grey, not either sweep's colour. Accuracy is a property of the
        #: network, not of the side of the layer being moved.
        ax.scatter(vals, [yy] * len(vals), color=MUTED, s=9,
                   edgecolor="none", zorder=4)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["train", "test"], fontsize=FS_SMALL)
    ax.set_ylim(-0.7, 1.7)
    #: The one accuracy axis in the paper that is NOT the paper-wide 10-100.
    #: Every network in all three sweeps sits between 97.3 and 99.9, so on the
    #: full scale the two rows are a single blob against the right-hand edge
    #: and the strip cannot be read against its own ticks, which is the only
    #: thing a reader would use it for. This strip is not making the paper's
    #: alignment-versus-accuracy comparison; it is answering the narrower
    #: question of whether the networks were fitting across the sweep, and
    #: 95-100 is the range that question lives in. Both ends are labelled so
    #: the window cannot be mistaken for the full scale, and the caption gives
    #: the ranges in text.
    ax.set_xlim(*A_ACC_XLIM)
    ax.set_xticks(list(A_ACC_XTICKS))
    tidy(ax, xlabel="accuracy, %")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _series(ax, x, y, ye, colour, marker, label=None, ls="-"):
    """One sweep of the second hidden layer, joined in sweep order."""
    ax.plot(x, y, color=colour, lw=0.8, ls=ls, zorder=2)
    #: Mean over seeds, capped +-1 s.d.: the spread is small, and a cap says
    #: it was measured.
    ax.errorbar(x, y, yerr=ye, fmt="none", ecolor=colour, elinewidth=0.6,
                capsize=1.5, capthick=0.6, zorder=3)
    ax.plot(x, y, color=colour, ls="none", marker=marker, ms=3.0,
            markeredgewidth=0, zorder=4, label=label)


def _sweep_plot(fig, px, pw, y_sc, xlabel, xticks, xticklabels, xlim,
                ylabel=None):
    ax = inset(fig, px, y_sc, pw, A_SC_H)
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ALIGN_LIM)
    ax.set_xticks(list(xticks))
    ax.set_xticklabels(list(xticklabels))
    ax.minorticks_off()
    ax.set_yticks(list(ALIGN_TICKS))
    tidy(ax, xlabel=xlabel, ylabel=ylabel)
    return ax


def panel_a(fig, bg, rect, d):
    """What the second hidden layer's alignment answers to.

    Top: the network's wiring density, swept by masking the first layer's
    fan-in -- an entirely upstream manipulation that still moves this layer's
    alignment over half its range. Bottom: the ratio of the two hidden widths,
    reached two different ways, which does not collapse onto one curve.
    """
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "a", "What the alignment answers to")

    #: No plot titles: each x label names its sweep.
    top = y0 + h - PAD - LETTER_LINE - 0.04
    px = x0 + PAD + A_FURN
    pw = (w - 2 * PAD) - A_FURN - A_RIGHT
    ys = stack(top, [(A_SC_H, A_XLAB + A_GAP_IN),
                     (A_ACC_H, A_XLAB + A_GAP_BLOCK),
                     (A_SC_H, A_XLAB + A_GAP_IN),
                     (A_ACC_H, A_XLAB)])

    # -- connection density --------------------------------------------------
    dg = d["degree_sweep"]
    ax = _sweep_plot(fig, px, pw, ys[0], "$M$ / 512",
                     (0.01, 0.1, 1.0), ("0.01", "0.1", "1"), (0.0055, 1.6),
                     ylabel=RHO_LABEL)
    _series(ax, [r["density"] for r in dg], [r["trained_pop1_rho"] for r in dg],
            [r["trained_pop1_rho_sd"] for r in dg], INK, "o")
    _r_s(ax, [r["density"] for r in dg], [r["trained_pop1_rho"] for r in dg])
    _acc_strip(fig, px, pw, ys[1], dg)

    # -- the ratio of the two hidden widths ----------------------------------
    sh, inp = d["shape_sweep"], d["input_sweep"]
    ax = _sweep_plot(fig, px, pw, ys[2], "$N_1$ / $N_2$", (0.25, 1, 4, 16),
                     ("¼", "1", "4", "16"), (0.18, 45))
    sweeps =((sh, A_LS_OUT, "s", "$N_2$ swept"),
              (inp, A_LS_IN, "o", "$N_1$ swept"))
    for rows, ls, mk, lab in sweeps:
        _series(ax, [r["hidden"][0] / r["hidden"][1] for r in rows],
                [r["trained_pop1_rho"] for r in rows],
                [r["trained_pop1_rho_sd"] for r in rows], INK, mk, lab, ls)
    #: Named inside the plot rather than in a key row: two entries, and the
    #: bottom left corner is empty in both series. Each name carries a sample
    #: of its line and marker, since both series are black.
    for k, (_, ls, mk, lab) in enumerate(sweeps):
        yk = 0.30 - 0.17 * k
        ax.plot([0.03, 0.13], [yk, yk], transform=ax.transAxes, color=INK,
                lw=0.8, ls=ls, zorder=4)
        ax.plot([0.08], [yk], transform=ax.transAxes, color=INK, ls="none",
                marker=mk, ms=3.0, markeredgewidth=0, zorder=4)
        ax.text(0.16, yk, lab, transform=ax.transAxes,
                fontsize=FS_TEXT, color=INK, ha="left", va="center")
    #: Pooled over both sweeps, as the ratio is the claim being tested. The
    #: 512 x 128 network is in both sweeps and is one network, so it is
    #: counted once: 12 networks, not 13 points.
    both = sh + inp
    nets = list({tuple(r["hidden"]): r for r in both}.values())
    _r_s(ax, [r["hidden"][0] / r["hidden"][1] for r in nets],
         [r["trained_pop1_rho"] for r in nets])
    _acc_strip(fig, px, pw, ys[3], both)


# ------------------------------------------------------------------ panel b
#: All three plots carry a grey accuracy axis on the right, so the right
#: margin is that axis, and the key sits in a row above the top plot.
#: Cut to what the furniture actually measures rather than to a round number:
#: the left column is a rotated 6 pt label (0.083) + its pad + the widest tick
#: number "0.9" (0.116) + tick pad and length, which is 0.265; the right column
#: is the same with "100", 0.288.
B_FURN, B_RIGHT = 0.28, 0.30
B_PLOT_H, B_XLAB, B_GAP, B_KEY_H = 0.74, 0.26, 0.10, 0.16
#: A key sits above the plot it explains, and it has to read as *above that
#: plot* rather than as part of the plot before it. So the space under a key
#: is larger than the space over it, and the two top plots -- which share a
#: y axis and ask one question of two sides of the layer -- are pulled
#: closer together than either is to a key.
#: The row above the bottom plot carries no key, so it is zero height and
#: only its gaps remain.
B_KEY_GAP, B_MKEY_H, B_MKEY_TOP = 0.06, 0.0, 0.04
B_SKEW_YLIM, B_SKEW_YTICKS = ALIGN_LIM, ALIGN_TICKS
#: The log-normal shape grid shared by the pixel and weight sweeps.
B_SIGMA_LIM, B_SIGMA_TICKS = (0.35, 3.15), (0.5, 1, 1.5, 2, 2.5, 3)
#: One accuracy range for all three plots, so the three answers are comparable
#: without rescaling by eye, and the paper-wide one so they are comparable with
#: every other figure.
B_ACC_YLIM, B_ACC_YTICKS = ACC_LIM, ACC_TICKS
#: Throughout panel b: a solid black line is the alignment, a dashed grey line
#: the accuracy of the same networks (``ACC_LS``, defined with the shared
#: styles). Every network here is ReLU, so the panel spends no colour on the
#: activation -- which is what lets one line style carry the *quantity* in all
#: three plots instead of only in the bottom one.


def _curve(ax, ax2, xx, yy, ee, aa, ae, mk="o"):
    """One sweep: alignment solid on ``ax``, accuracy dashed on ``ax2``.

    Mean over seeds with capped +-1 s.d. bars on both. Bars rather than a
    band: the seed spread is a few thousandths of rho, and a band that thin
    reads as no error at all, where a cap says it was measured.
    """
    ax2.errorbar(xx, aa, yerr=ae, color=MUTED, lw=0.9, ls=ACC_LS,
                 marker=mk, ms=2.4, markeredgewidth=0, elinewidth=0.6,
                 capsize=1.5, capthick=0.6, zorder=1)
    ax.errorbar(xx, yy, yerr=ee, color=INK, lw=1.1, marker=mk, ms=2.8,
                markeredgewidth=0, elinewidth=0.6, capsize=1.5,
                capthick=0.6, zorder=3)


def acc_axis(ax, label=False):
    """The grey right-hand axis carrying test accuracy.

    Fixed range rather than autoscaled: what these plots are for is whether the
    fit moves when the alignment does, and an axis rescaled to each plot's own
    accuracies would hide exactly that.
    """
    ax2 = ax.twinx()
    ax2.patch.set_alpha(0)
    ax2.set_ylim(*B_ACC_YLIM)
    ax2.set_yticks(list(B_ACC_YTICKS))
    if label:
        ax2.set_ylabel("test acc, %", fontsize=FS_TEXT, color=MUTED,
                       labelpad=0.3)
    ax2.tick_params(labelsize=FS_SMALL, pad=0.8, length=2, colors=MUTED)
    for sp in ("top", "left", "bottom"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["right"].set_color(MUTED)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_alpha(0)
    return ax2


def panel_b(fig, bg, rect, d):
    """Three ways to disturb a layer, and which of them the alignment feels.

    Heavy tails on the input and heavy tails in the weights cost it nothing,
    out to distributions far past anything a network would be given on purpose.
    The *size* of the initialisation does cost it, and that is the one plot
    worth an accuracy axis: a halved alignment could otherwise be a broken fit.
    """
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "b", "What breaks it")

    top = y0 + h - PAD - LETTER_LINE
    px = x0 + PAD + B_FURN
    pw = (w - 2 * PAD) - B_FURN - B_RIGHT
    #: The key sits on the letter's line, so it costs the column no height.
    y_key = top + (LETTER_LINE - B_KEY_H) / 2
    ys = stack(top - 0.04, [(B_PLOT_H, B_XLAB + B_GAP),
                            (B_PLOT_H, B_XLAB + B_MKEY_TOP),
                            (B_MKEY_H, B_KEY_GAP),
                            (B_PLOT_H, B_XLAB)])
    y_p0, y_p1, y_mkey, y_p2 = ys

    #: Every convention in this panel is drawn as the mark it stands for rather
    #: than described in words, and the key -- solid alignment against dashed
    #: accuracy -- sits directly above the plots it applies to.
    #:
    #: Entries are laid out from their measured widths at 5.4 pt and centred on
    #: the panel, so a key reads as a caption for the column of plots under it
    #: rather than as a ragged left-hand list.
    def key_line(y, entries):
        #: Widths are *measured*, not tabulated.
        wid = [text_width(fig, t, FS_TEXT) for _, t, _ in entries]
        span = sum(0.16 + tw for tw in wid) + 0.12 * (len(entries) - 1)
        # +0.02 for the stroke: a 1.1 pt line centred exactly on the pad puts
        # half its width outside it, which the trim check sees.
        kx = max(x0 + PAD + 0.02, x0 + w / 2 - span / 2)
        for (draw, text, colour), tw in zip(entries, wid):
            draw(kx, y)
            bg.text(kx + 0.16, y, text, fontsize=FS_TEXT, color=colour,
                    ha="left", va="center")
            kx += 0.16 + tw + 0.12

    def line_mark(colour, ls):
        return lambda kx, y: bg.plot([kx, kx + 0.12], [y, y], color=colour,
                                     lw=1.1, ls=ls)

    def marker_mark(mk):
        return lambda kx, y: bg.plot([kx + 0.05], [y], marker=mk, ms=3.0,
                                     color=INK, markeredgewidth=0)

    key_line(y_key + B_KEY_H * 0.5,
             [(line_mark(INK, "-"), SYM_SECOND, INK),
              (line_mark(MUTED, ACC_LS), "accuracy", INK)])

    # -- heavy tails on the input and in the weights --------------------------
    #: Both plots are log-normal sweeps on one grid of shape parameters, drawn
    #: against that parameter on identical axes: the same question asked of
    #: the two sides of the layer over the same range, readable against each
    #: other without rescaling by eye. Their *measured* skew differs at equal
    #: sigma -- the pixels have only 255 levels to spread over -- and is in
    #: the caption rather than on the axis.
    def sigma_plot(y, rows, xlabel, top=False):
        ax = inset(fig, px, y, pw, B_PLOT_H)
        ax2 = acc_axis(ax, label=top)
        arm = sorted((r["sigma"], r["pcor_trained"], r["pcor_trained_sd"],
                      r["test_acc"], r["test_acc_sd"]) for r in rows)
        _curve(ax, ax2, *(np.array(v) for v in zip(*arm)))
        ax.set_xlim(*B_SIGMA_LIM)
        ax.set_xticks(B_SIGMA_TICKS)
        ax.set_ylim(*B_SKEW_YLIM)
        ax.set_yticks(B_SKEW_YTICKS)
        tidy(ax, xlabel=xlabel, ylabel=RHO_LABEL if top else None)

    sigma_plot(y_p0, d["pixel_q_c"], r"$\sigma$ of pixel",
               top=True)
    sigma_plot(y_p1, d["init_q_c"], r"$\sigma$ of $|W|$")

    # -- and the size of the initialisation ---------------------------------
    sq = d["scale_q_c"]
    scales = sorted({r["scale"] for r in sq})
    ax = inset(fig, px, y_p2, pw, B_PLOT_H)
    ax2 = acc_axis(ax)
    #: One start, the sigma = 2 log-normal, so the plot needs no key of its
    #: own; the start is named on the axis.
    for name, mk in (("log-normal", "o"),):
        rows = sorted((r["scale"], r["pcor_trained"], r["pcor_trained_sd"],
                       r["test_acc"], r["test_acc_sd"])
                      for r in sq if r["shape"] == name)
        _curve(ax, ax2, *(np.array(v) for v in zip(*rows)), mk=mk)
    ax.set_xscale("log", base=2)
    ax.set_xlim(scales[0] * 0.85, scales[-1] * 1.18)
    ax.set_ylim(*ALIGN_LIM)
    ax.set_yticks(list(ALIGN_TICKS))
    ax.set_xticks(scales)
    ax.set_xticklabels(["%g" % c for c in scales])
    tidy(ax, xlabel=r"initialisation scale $c$")


def schematic(fig, x, y, w, h):
    """A bare axes with equal aspect, so a circle drawn in it is a circle."""
    ax = inset(fig, x, y, w, h)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, h / w)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.patch.set_alpha(0)
    return ax


# ------------------------------------------------------------------ panel c
#: ResNet stage, in four hues the rest of the figure does not use -- and in
#: particular neither blue nor red, which in this panel mean the input and
#: output side.
STAGE_C = ["#1b9e77", "#e69f00", "#7b3294", "#8c6d31"]
C_XLAB, C_FURN = 0.18, 0.32
#: The top block: the spatial diagram on the left, and the two kernel grids
#: stacked in a right column of width ``C_KERN_W``. K(l -> l+1) is the upper
#: grid and K(l-1 -> l) the lower, in the order of the layers they connect.
C_TOP_H, C_KERN_W = 1.58, 0.70
#: Air between the grids and the diagram, and between the top block and the
#: strip, so they read as steps rather than one drawing.
C_GAP_KD, C_GAP_DS = 0.14, 0.08
#: How far the top block sits below the letter's line.
C_DROP = 0.08
#: The kernel values both diagrams draw. ``C_K_IN[c]`` is the 3x3 kernel from
#: channel c of l-1 into channel i -- row i of K^l, which is u_i; ``C_K_OUT[c]``
#: the kernel from channel i into channel c of l+1 -- column i of K^(l+1),
#: v_i. The spatial diagram is one-dimensional, so it draws each kernel's
#: middle row.
#: One grey per feature, shared by the grids' feature markers and the
#: diagram's feature maps. Kernel channel c (top to bottom, left to right in a
#: grid) is diagram stack slot 2 - c (top to bottom), so it takes
#: ``C_SHADE[2 - c]``; feature i, c = 1, is the middle grey in both.
C_SHADE = (PAPER, "#c9ced6", "#8a929e")
#: The same three steps in the input side's blue and the output side's red.
#: In the diagram, layer l-1 (what channel i reads) is blue, l+1 (what it
#: drives) red, and l itself grey; the grids' markers follow the layer each
#: grid stands beside.
C_SHADE_IN = (PAPER, "#b9cfe9", "#6d9bd2")
C_SHADE_OUT = (PAPER, "#f2c3c9", "#e07e8b")
_KR = np.random.default_rng(7)
C_K_IN = _KR.uniform(0.25, 1.0, (3, 3, 3))
C_K_OUT = _KR.uniform(0.25, 1.0, (3, 3, 3))


def _kernel_slices(fig, bg, x, y, w, h):
    """Where a channel's two vectors come from: a column and a row of kernels.

    ``K^(l+1)`` carries the population on; its column ``i`` is the outgoing
    ``v_i``, with the channel's BatchNorm gain folded in. ``K^l`` (channels of
    l by channels of l-1, each entry a 3x3 kernel) feeds the population; its
    row ``i`` flattened is channel i's incoming vector ``u_i``. Stacked in that
    order in a column of width ``w``: the first with its label over it at the
    top of the column, the second with its label under it at the foot.
    Returns their vertical centres, so the diagram beside them can put its
    l+1 and l-1 layers level with them.
    """
    #: Three channels a side, the same three the spatial diagram stacks at
    #: every grid position, so i is the middle one in both. Untitled: the
    #: label on each grid names the vector it holds, and the caption the
    #: kernel. ``head`` is the label over the upper grid; ``foot`` the feature
    #: markers and label under the lower one.
    n, head, foot = 3, 0.13, 0.19
    cell = min(0.15, (w - 0.14) / n)
    px = cell * 0.82 / 3.0
    gx = x + 0.12
    tops = (y + h - head, y + foot + n * cell)         # top edges of the grids
    centres = [t - n * cell / 2 for t in tops]
    #: The grids themselves sit ``inward`` closer to l than the layers they
    #: stand beside, so the pair reads as one group around the middle layer.
    inward = 0.02
    tops = (tops[0] - inward, tops[1] + inward)
    #: One row of column markers serves both grids: the two kernels read the
    #: same three channels of l along their columns, so the markers sit in
    #: the gap between the grids, midway.
    y_cols = (tops[0] - n * cell + tops[1]) / 2
    for g, (col, sel_row) in enumerate(((OUT_C, False), (IN_C, True))):
        gy = tops[g]
        for r in range(n):
            for c in range(n):
                hot = (r == 1) if sel_row else (c == 1)
                ox, oy = gx + c * cell, gy - (r + 1) * cell
                kern = (C_K_IN[c] if sel_row else C_K_OUT[r]) if hot else None
                for a in range(3):
                    for b in range(3):
                        #: Row a = 2 is the kernel's top row on the page.
                        v = kern[2 - a, b] if hot else 0.0
                        bg.add_patch(Rectangle(
                            (ox + b * px, oy + a * px), px * 0.92, px * 0.92,
                            facecolor=col if hot else HAIRLINE,
                            alpha=v if hot else 0.55, linewidth=0, zorder=3))
        gb = gy - n * cell
        #: Feature markers in the diagram's shades, by the layer each grid
        #: stands beside: the column grid's side dots red (l+1), the row
        #: grid's blue (l-1), and the one row of column dots between them
        #: grey, level with the middle layer l.
        rm = 0.022
        side = C_SHADE_IN if sel_row else C_SHADE_OUT
        for k in range(n):
            bg.add_patch(Circle((gx - 0.045, gy - (k + 0.5) * cell), rm,
                                facecolor=side[2 - k], edgecolor=MUTED,
                                linewidth=0.35, zorder=4))
            if not sel_row:
                bg.add_patch(Circle((gx + (k + 0.5) * cell, y_cols), rm,
                                    facecolor=C_SHADE[2 - k],
                                    edgecolor=MUTED, linewidth=0.35, zorder=4))
        if sel_row:
            bg.text(gx + n * cell / 2, gb - 0.03, "row $i$ = $u_i$",
                    fontsize=FS_TEXT, color=col, ha="center", va="top")
        else:
            bg.text(gx + n * cell / 2, gy + 0.02, "column $i$ = $v_i$",
                    fontsize=FS_TEXT, color=col, ha="center", va="bottom")
    return centres


#: The spatial picture of a convolution. Each layer is ``C_NCH`` feature maps,
#: one row per feature (told apart by fill), with locations along the row --
#: so the horizontal axis is space and a row is one feature.
C_NPOS, C_NCH, C_FOCAL, C_COPY = 9, 3, 3, 7


def _channel_diagram(fig, x, y, w, h, rows):
    """A convolution as a spatial network, and channel i's two fans in it.

    Channel ``i`` at one position (black) receives from the neighbouring
    positions of layer l-1, from every channel there, with a strength set by
    the pair of channels and the offset -- row i of ``K^l``, the kernel above,
    which is ``u_i``. It sends to the neighbouring positions of layer l+1 the
    same way -- column i of ``K^(l+1)``, ``v_i``. The same channel at another
    position (grey) carries the identical pattern: translation equivariance,
    which is why one ``u_i`` and one ``v_i`` describe the channel everywhere.
    """
    ax = schematic(fig, x, y, w, h)
    #: The axes run 0..1 across the width, so every size below is written in
    #: inches and multiplied by ``u``: the dots keep their size whatever room
    #: the diagram gets. ``rows`` are the heights, in figure inches, of l+1
    #: and l-1 -- level with the two kernel grids beside the diagram.
    u = 1.0 / w
    hi, lo = ((yy - y) * u for yy in rows)
    ys = (hi, (hi + lo) / 2, lo)                     # l+1, l, l-1
    xs = np.linspace(0.20 * u, 1.0 - 0.05 * u, C_NPOS)
    dy = 0.105 * u                                   # feature-map spacing
    off = (np.arange(C_NCH) - (C_NCH - 1) / 2) * dy
    r = 0.027 * u
    pad = 0.03 * u                                   # around the two groups
    box = "round,pad=0,rounding_size=%g" % (0.03 * u)
    ic = 1                                           # channel i
    #: The kernels' middle rows, so a line is as strong as its pixel above.
    w_in, w_out = C_K_IN[:, 1, :], C_K_OUT[:, 1, :]
    #: Kernel channel c (left to right in K^l, top to bottom in K^(l+1)) sits
    #: at stack slot top to bottom here, so i is the middle of both.
    slot = lambda c: C_NCH - 1 - c                  # noqa: E731

    def fan(p, colour, grey):
        """Channel i at position p: its incoming and outgoing fans."""
        cx, cy = xs[p], ys[1] + off[ic]
        for row, wts, col in ((2, w_in, colour[0]), (0, w_out, colour[1])):
            for c in range(C_NCH):
                for k, dx in enumerate((-1, 0, 1)):
                    a = wts[c, k]
                    t = (a - 0.25) / 0.75
                    ax.plot([xs[p + dx], cx], [ys[row] + off[slot(c)], cy],
                            color=MUTED if grey else col,
                            lw=0.3 + 0.9 * t, alpha=(0.6 * a) if grey else a,
                            solid_capstyle="round", zorder=2)

    fan(C_COPY, (IN_C, OUT_C), grey=True)
    fan(C_FOCAL, (IN_C, OUT_C), grey=False)
    #: A feature is a row, its locations run along it: three neighbouring
    #: dots in one row are one feature at three locations -- what one kernel
    #: row above holds.
    bw, bh = 2 * r + pad, 2 * off[-1] + 2 * r + pad
    #: l+1 in the output side's shades, l in grey, l-1 in the input side's.
    for yy, shade in zip(ys, (C_SHADE_OUT, C_SHADE, C_SHADE_IN)):
        for xx in xs:
            for c in range(C_NCH):
                ax.add_patch(Circle((xx, yy + off[c]), r, facecolor=shade[c],
                                    edgecolor=MUTED, linewidth=0.35, zorder=5))
    ax.add_patch(Circle((xs[C_FOCAL], ys[1] + off[ic]), r * 1.25,
                        facecolor=INK, edgecolor=INK, linewidth=0.4, zorder=6))
    ax.add_patch(Circle((xs[C_COPY], ys[1] + off[ic]), r * 1.25,
                        facecolor=MUTED, edgecolor=MUTED, linewidth=0.4,
                        zorder=6))
    #: The focal channel's inputs as one group: the three neighbouring
    #: positions of l-1, every channel at each -- its receptive field.
    gx0 = xs[C_FOCAL - 1] - bw / 2 - pad
    gx1 = xs[C_FOCAL + 1] + bw / 2 + pad
    #: Its inputs (l-1) and its outputs (l+1), each as one group.
    for yy, col in ((ys[2], IN_C), (ys[0], OUT_C)):
        ax.add_patch(FancyBboxPatch(
            (gx0, yy - bh / 2 - pad), gx1 - gx0, bh + 2 * pad,
            boxstyle=box, facecolor=col, alpha=0.10, edgecolor="none",
            zorder=1))
        ax.add_patch(FancyBboxPatch(
            (gx0, yy - bh / 2 - pad), gx1 - gx0, bh + 2 * pad,
            boxstyle=box, facecolor="none", edgecolor=col, linewidth=0.6,
            zorder=4))
    #: The feature: channel i, named where it sits.
    ax.text(xs[C_FOCAL] - bw / 2 - 0.02 * u, ys[1] + off[ic], "$i$",
            fontsize=FS_TEXT, color=INK, ha="right", va="center", zorder=7)
    for yy, lab, col in (((ys[2] + ys[1]) / 2, "$u_i$", IN_C),
                         ((ys[1] + ys[0]) / 2, "$v_i$", OUT_C)):
        ax.text(xs[C_FOCAL + 1] + 0.09 * u, yy, lab, fontsize=FS_TEXT,
                color=col, ha="left", va="center")
    for yy, lab in zip(ys, (r"$\ell{+}1$", r"$\ell$", r"$\ell{-}1$")):
        ax.text(xs[0] - r - 0.035 * u, yy, lab, fontsize=FS_TEXT, color=MUTED,
                ha="right", va="center")


def _conv_strip(fig, bg, x, y, w, h, c):
    """What the alignment reads in each of the 32 populations."""
    ax = inset(fig, x + C_FURN, y + C_XLAB + 0.04, w - C_FURN - 0.03,
               h - C_XLAB - 0.06)
    rng = np.random.default_rng(4)
    #: Trained against untrained only. The centre-tap control (only the middle
    #: pixel of each 3x3 kept) is not drawn: the kernel's spatial extent is
    #: part of a channel's connection profile, so taking it away is not a
    #: control on the alignment but a different object. Its numbers are in
    #: ``fig5c.json`` and in the methods.
    for state, xx, face in (("untrained", 0, PAPER), ("trained", 1, None)):
        for p in c["populations"][state]:
            col = STAGE_C[p["stage"]]
            ax.scatter([xx + rng.uniform(-0.19, 0.19)], [p["r"]], s=7,
                       linewidths=0.6, zorder=4,
                       facecolor=face or col, edgecolor=col)
    ax.axhline(0, color=HAIRLINE, lw=0.6, zorder=1)
    ax.set_xlim(-0.5, 1.5)
    #: The one alignment axis in the paper that is not ``ALIGN_LIM``: about a
    #: third of the untrained populations (12 of 32 at He initialisation) and
    #: one trained population read below zero, and a floor at 0 would hide them.
    ax.set_ylim(ALIGN_LIM_NEG[0], ALIGN_LIM[1])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["untrained", "trained"], fontsize=FS_SMALL)
    ax.set_yticks(list(ALIGN_TICKS))
    tidy(ax, ylabel=RHO_LABEL)
    for k, key in enumerate(("untrained", "trained")):
        ax.text(k, 0.94, "%d/%d" % (c["n_sig_%s" % key], c["n_populations"]),
                fontsize=FS_TEXT, color=INK, ha="center", va="center")
    #: Populations aligned at a Holm-corrected p < 0.01 (two-sided Mantel
    #: permutation test, positive r) -- the correction is the caption's.
    ax.text(0.5, 0.94, "$p$<%s" % ("%g" % c.get("alpha", 0.01)).lstrip("0"), fontsize=FS_TEXT, color=MUTED, ha="center",
            va="center")
    per_in = 2.0 / (w - C_FURN - 0.03)       # data units per inch on x
    ky, kx = 0.80, -0.48
    ax.text(kx, ky, "stage", fontsize=FS_TEXT, color=INK, ha="left",
            va="center")
    kx += (text_width(fig, "stage", FS_TEXT) + 0.05) * per_in
    for k in range(4):
        ax.scatter([kx + 0.03], [ky], s=7, linewidths=0, zorder=6,
                   facecolor=STAGE_C[k], clip_on=False)
        ax.text(kx + 0.03 + 0.04 * per_in, ky, str(k + 1), fontsize=FS_TEXT,
                color=STAGE_C[k], ha="left", va="center")
        kx += (0.04 + text_width(fig, str(k + 1), FS_TEXT) + 0.07) * per_in + 0.03


def panel_c(fig, bg, rect, d):
    """A channel is a neuron -- the mapping, then the reading.

    One column, top to bottom: a channel's two vectors as a row and a column
    of the kernel tensors; the same connections flattened into one channel's
    fans; and the reading in all 32 channel populations of ImageNet
    ResNet-50, trained against untrained. The architecture is the caption's.
    """
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "c", "A channel is a neuron")
    top = y0 + h - PAD - LETTER_LINE
    L, R = x0 + PAD, x0 + w - PAD
    bot = y0 + PAD
    #: The top block starts on the letter's line: the upper grid's title sits
    #: beside the letter.
    y_top = top + LETTER_LINE - C_TOP_H - C_DROP
    #: The diagram on the left, from the panel's edge; the kernel grids in a
    #: column on the right, the column grid level with l+1 and the row grid
    #: with l-1.
    rows = _kernel_slices(fig, bg, R - C_KERN_W, y_top, C_KERN_W, C_TOP_H)
    _channel_diagram(fig, L, y_top, R - C_KERN_W - C_GAP_KD - L, C_TOP_H,
                     rows)
    _conv_strip(fig, bg, L, bot, R - L, y_top - C_GAP_DS - bot, d["conv"])


# ------------------------------------------------------------------ assembly
#: One key per panel that its data must carry, and the script that writes it.
#: Each panel is prepared by its own script, so any one can be rebuilt without
#: the others' runs on disk; a panel whose data is not there is skipped by name
#: rather than raising a KeyError from inside the drawing code.
SPEC = (("a", panel_a, R_A, "degree_sweep"),
        ("b", panel_b, R_B, "scale_q_c"),
        ("c", panel_c, R_C, "conv"))
PREP = {"a": "code/fig5/prepare_a.py", "b": "code/fig5/prepare_b.py",
        "c": "code/fig5/prepare_c.py"}


def available(d):
    """The panels that can be drawn, and a line naming any that cannot."""
    have = [(l, fn, r) for l, fn, r, key in SPEC if key in d]
    for letter in sorted({l for l, _, _, key in SPEC if key not in d}):
        print(f"  panel {letter}  skipped -- no data; python {PREP[letter]}")
    return have


def save(fig, folder, stem):
    os.makedirs(folder, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(folder, f"{stem}.{ext}"), dpi=RASTER_DPI)


def build_composite(d):
    fig, bg = canvas(FIG_W, FIG_H)
    for _, fn, rect in available(d):
        fn(fig, bg, rect, d)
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
