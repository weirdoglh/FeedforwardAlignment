"""Figure 7 -- local alignment in connectomes.

a and d across the top; b and c along the bottom.

    a  so is a worm and a fly      five connectomes: the three readings on
       neuron                      adjacency, each against its baseline.
    b  whether pairs share         FlyWire's second order in the yes-or-no
                                   plane, in the observed graph and in the
                                   rewired graph a reads it against.
    c  how much, when they share   FlyWire's second order pair by pair, over
                                   the pairs sharing a partner on both sides.
    d  local against global        the two readings are not substitutes. The
                                   local one is tied to the hidden basis and the
                                   global one is not -- which is why only the
                                   local one needs something outside the network
                                   to say what a neuron is.

**The alignment is one definition everywhere in this paper.** For a population
of ``h`` units sitting between an incoming ``W_pre`` and an outgoing ``W_post``,
build the two quadratic Grams over the *same* units,

    G_in  = W_pre W_pre^T          G_out = W_post^T W_post

take the **strict upper triangle** of each -- every unordered pair once, the
diagonal excluded -- and correlate the two vectors. In a connectome the unit is
a cell and the two matrices are its row and column of the ADJACENCY matrix
(``A_ij`` = 1 if i synapses onto j), in a, b and c alike. Which synapses exist is
itself set by plasticity, so adjacency is not a pre-learning substrate; it is
the part of the wiring every reconstruction measures reliably. Connectome
readings are Pearson correlations on log(1 + value): shared-partner counts are
heavy-tailed, and on the raw scale a few hub pairs carry most of the
covariance -- and the degree-preserving rewiring keeps those hubs, so the raw
margin mostly reads the degree sequence.

The global reading of panel d is a different object built from the same two
Grams: the overlap of their leading eigenspaces, ``||U_k^T V_k||_F^2 / k``,
rescaled by its chance level ``k/h``. It is invariant to an orthogonal rotation
of the hidden basis; the local reading is not, which is the whole content of
panel d.

Everything is read from ``processed/fig7/fig7.json`` and
``fig7_scatter.npz``; this script only draws.

    python code/fig7/prepare.py      # once
    python code/fig7/figure.py
"""

from __future__ import annotations

import json
import os
import sys


import numpy as np
from matplotlib.colors import to_rgb

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from style import (ALIGN_LIM, ALIGN_TICKS,
                   FS_SMALL, FS_TEXT, HAIRLINE,
                   INK, MUTED, PAPER, PAD, SYN_C,
                   canvas, inset, panel, use_paper_style, validate)
#: ``lib/stats.py`` by its path: ``lib/__init__`` imports torch, which the
#: figure environment lacks.
import importlib.util as _ilu                                     # noqa: E402
_spec = _ilu.spec_from_file_location(
    "lib_stats", os.path.join(_ROOT, "lib", "stats.py"))
ST = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(ST)

MM = 1.0 / 25.4
LETTER_LINE = 0.20

#: Two rows. Top: a, the readings, across the left, and d, local against
#: global, at the right. Bottom: a's second order taken apart on FlyWire --
#: b, whether pairs share; c, how much, when they share.
A_MM, D_MM = (108.0, 70.0), (72.0, 70.0)
#: The bottom row: b, two scatters of the yes-or-no plane; c, two scatters
#: with their marginals.
#: Its height is what c's scatters need at the width c has.
B_MM, C_MM = (78.0, 52.0), (102.0, 52.0)
FIG_MM = (180.0, 122.0)
FIG_W, FIG_H = FIG_MM[0] * MM, FIG_MM[1] * MM

OUT = os.path.join(_ROOT, "figures", "main")
#: The submission filename: the composite is written as
#: ``figures/main/Fig7.{pdf,svg,png}``.
STEM = "Fig7"
RASTER_EPI = 600


def _rect(x_mm, y_mm, size_mm):
    return (x_mm * MM, y_mm * MM, size_mm[0] * MM, size_mm[1] * MM)


R_A = _rect(0.0, 52.0, A_MM)       # connectomes, on adjacency
R_B = _rect(0.0, 0.0, B_MM)        # FlyWire, whether pairs share
R_C = _rect(78.0, 0.0, C_MM)       # FlyWire, how much, when they share
R_D = _rect(108.0, 52.0, D_MM)     # local against global


def load():
    folder = os.path.join(_ROOT, "processed", "fig7")
    with open(os.path.join(folder, "fig7.json")) as fh:
        return json.load(fh)


def tidy(ax, xlabel=None, ylabel=None, size=FS_TEXT):
    """Axis furniture, black. Grey furniture on a 60 mm panel reads as faded
    rather than as subordinate."""
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS_SMALL, pad=1.2, length=2, colors=INK)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=size, color=INK, labelpad=1.0)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=size, color=INK, labelpad=1.5)


# ------------------------------------------------------------------ panel a
A_XLAB, A_FURN, A_KEY_H = 0.24, 0.42, 0.30
#: The key's columns, a fixed step apart rather than a third of the plot
#: each: across a 115 mm panel thirds left wide gaps between the entries.
A_KEY_STEP = 1.05

#: One set of names for panels a and d. Five slots leave 7.5 mm each, under
#: "C. elegans"'s 9.11, so the worms name their sex on a second line.
SHORT = {"celegans": "C. elegans\nherm.", "celegans_male": "C. elegans\nmale",
         "flywire": "FlyWire", "malecns": "MaleCNS", "microns": "MICrONS"}
#: The rewired graph, the null panel d's connectomes are read against, in
#: black.
REWIRE_C = INK
#: Panel a's baselines, all three: black and solid.
BASE_C = INK
A_OFF = (-0.26, 0.0, 0.26)


#: Below this share of a sample's output edges free to move, the second
#: order's rewiring, which keeps the inputs, leaves the baseline near the
#: observed wiring by construction: the reading is marked not testable.
MIN_FREE = 0.5


def stars(c, key):
    """The mark for one test of ``c``, stars when the reading differs from
    its baseline -- two-sided, uncorrected (``lib/stats.py``): for the flies'
    second order, the Monte Carlo p of each of 25 disjoint samples against
    its own 200 rewirings (``_mc``: ** when all pass p < 0.01, otherwise
    "n.s."; counts and Cohen's q are Supplementary Table 1's), the Monte
    Carlo permutation p against the 200-draw null for a population read
    whole (**, p < 0.01) -- "n.s." when it does not, and "n.t." for a second
    order whose rewiring could move less than ``MIN_FREE`` of the output
    edges."""
    if not np.isfinite(c[key + "_q"]):
        #: No pair of the class shares a partner: the reading is undefined.
        return "–"
    if key.startswith("r2") and c.get("free_out", 1.0) < MIN_FREE:
        return "n.t."
    if key + "_mc" in c:
        return ST.per_sample_mark(c[key + "_mc"])
    #: One level per test (``lib.stats``): ** at p < 0.01 for the Monte
    #: Carlo test of a reading read whole.
    return ST.mark(c[key + "_p_diff"], c[key + "_test"])


#: Reciprocity's own axis in panel a: on the right, in the synapse's colour,
#: both axes 0.0 to 1.0 (``RECIP_SCALE`` is the right axis's scale against
#: the left's).
RECIP_C = SYN_C
RECIP_SCALE = 1.0
RECIP_TICKS = (0.0, 0.5, 1.0)
#: The room the right axis takes from the plot's width: ticks and label.
RECIP_FURN = 0.36


def _a_readings(fig, bg, rect, d, ylim, ylabel):
    """The same measurement on wiring nobody trained -- at three orders.

    All three series are read on ADJACENCY -- ``A_ij`` = 1 if i synapses onto
    j. Each is a Pearson correlation on log(1 + value):

        reciprocity   corr(A_ij, A_ji) over ordered pairs i != j of the
                      eligible subgraph -- for 0/1 entries the phi
                      coefficient; its null is 0.
        first order   each cell's in-degree against its out-degree.
        second order  ``G_in = A^T A`` and ``G_out = A A^T`` on the selected
                      cells: the number of partners two cells share.

    Every reading is taken on 200 random samples of cells, each against a
    baseline graph built on that sample. Reciprocity and the first order are
    read against the SHUFFLED graph -- the same number of 1s, placed at
    random. The second order is read against the REWIRED graph, which keeps
    the sample's inputs and rewires its outputs, every degree kept, and it
    lands high because much of the shared-partner structure follows from the
    degree sequence alone.

    Reciprocity sits on a right-hand axis of its own, in ``RECIP_C`` at
    ``RECIP_SCALE`` of the main one.
    """
    x0, y0, w, h = rect
    top = y0 + h - PAD - LETTER_LINE
    L, R = x0 + PAD, x0 + w - PAD
    order = ["celegans", "celegans_male", "flywire", "malecns", "microns"]
    by = {c["key"]: c for c in d["connectome"]}
    cs = [by[k] for k in order if k in by]

    #: The plot fills the panel under the key, down to the tick labels' room.
    y_plot = y0 + PAD + A_XLAB
    ax = inset(fig, L + A_FURN, y_plot, R - L - A_FURN - RECIP_FURN,
               top - A_KEY_H - y_plot)
    lim = ylim
    ax2 = ax.twinx()
    ax2.set_ylim(lim[0] * RECIP_SCALE, lim[1] * RECIP_SCALE)
    xs = np.arange(len(cs))
    #: Each statistic joined to its own baseline by a hairline, so the three
    #: vertical distances -- what each observed value has above its baseline
    #: -- can be compared at a glance. Those distances are the panel.
    #: Every mark is a mean over the same 200 samples of cells (the worm and
    #: MICrONS are read whole, so their observed values are fixed and only the
    #: baselines vary), with its sd; each sample got its own baseline graph.
    #: Reciprocity and the first order are read against the SHUFFLED graph --
    #: the same number of 1s, placed at random; the second order against the
    #: REWIRED graph, which keeps every degree, because the shuffled graph
    #: would credit it with the degree structure too.
    #: The first order is read against the axon shuffled over every cell.
    #: Every baseline is black and solid: for now each is the random one --
    #: shuffled graph, shuffled axon, rewired graph -- and the shape says
    #: which reading it belongs to.
    series = ((A_OFF[0], "D", 20, "recip", "recip_shuf", BASE_C),
              (A_OFF[1], "s", 24, "r1", "r1_axon", BASE_C),
              (A_OFF[2], "o", 27, "r2_A", "r2_A_null", BASE_C))
    for o, mk, size, obs, base, bc in series:
        on2 = obs == "recip"
        tx = ax2 if on2 else ax
        col = RECIP_C if on2 else INK
        if on2:
            bc = RECIP_C
        #: Data units of the axis the series sits on.
        unit = RECIP_SCALE if on2 else 1.0
        m = np.array([c[obs + "_mean"] for c in cs])
        e = np.array([c[obs + "_sd"] for c in cs])
        bm = np.array([c[base + "_mean"] for c in cs])
        be = np.array([c[base + "_sd"] for c in cs])
        for k in range(len(cs)):
            tx.plot([k + o, k + o], [bm[k], m[k]], color=HAIRLINE, lw=0.7,
                    zorder=1)
        tx.errorbar(xs + o, m, yerr=e, fmt="none", ecolor=col,
                    elinewidth=0.6, capsize=1.2, capthick=0.6, zorder=6)
        tx.scatter(xs + o, m, s=size, marker=mk, facecolor=PAPER,
                   edgecolor=col, linewidths=0.9, zorder=7)
        #: The baseline is the reading's own shape, solid: hollow is what was
        #: measured, solid what it is measured against. A little smaller, so
        #: a reading that sits on its baseline still shows its outline.
        #: ``clip_on=False``, because a shuffled baseline sits at 0, the
        #: bottom of the axis, where a clipped marker reads as a smudge.
        tx.errorbar(xs + o, bm, yerr=be, fmt="none", ecolor=bc,
                    elinewidth=0.6, capsize=1.2, capthick=0.6, zorder=4,
                    clip_on=False)
        tx.scatter(xs + o, bm, s=0.75 * size, marker=mk, facecolor=bc,
                   edgecolor=bc, linewidths=0, zorder=5, clip_on=False)
        #: The test against that baseline (``stars``).
        #: Over whichever is higher, the reading or its baseline: a reading
        #: can fall below its rewired baseline (Figure 7).
        for k, c in enumerate(cs):
            tx.text(k + o, max(m[k] + e[k], bm[k] + be[k]) + 0.03 * unit,
                    stars(c, obs), fontsize=FS_SMALL, color=col, ha="center",
                    va="bottom", zorder=8)
    ax.axhline(0, color=HAIRLINE, lw=0.6, zorder=1)
    ax.set_xlim(-0.5, len(cs) - 0.5)
    #: Room under zero for the shuffled baselines' sd, which straddles it.
    ax.set_ylim(*lim)
    ax.set_yticks(list(ALIGN_TICKS))
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[c["key"]] for c in cs], fontsize=FS_TEXT)
    #: All three series are Pearson correlations (on log(1 + value)), the
    #: statistic the networks are read with, so the axis takes the paper's
    #: symbol for it.
    tidy(ax, ylabel=ylabel)
    #: The right axis, in reciprocity's colour throughout.
    for sp in ("top", "left", "bottom"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["right"].set_color(RECIP_C)
    ax2.set_yticks(list(RECIP_TICKS))
    ax2.tick_params(labelsize=FS_SMALL, pad=1.2, length=2, colors=RECIP_C)
    ax2.set_ylabel("reciprocity", fontsize=FS_TEXT, color=RECIP_C,
                   labelpad=2.0, rotation=270, va="bottom")

    #: Two rows above the plot: the three statistics, then their baselines.
    #: What each statistic is computed on is the caption's business; the key
    #: only has to attach a shape to a name. The key sits on a fixed
    #: three-column grid, so the two rows align and the marks sit in a column
    #: of their own. The marks are smaller than the plotted ones on purpose:
    #: a key says which shape, not how big.
    kw = A_KEY_STEP
    def key_at(y, entries):
        for col, entry in enumerate(entries):
            mk, fc, ec, lw, text = entry[:5]
            tc = entry[5] if len(entry) > 5 else INK
            kx = L + A_FURN + col * kw
            ax.scatter([kx], [y], s=9, marker=mk, facecolor=fc, edgecolor=ec,
                       linewidths=lw * 0.85, zorder=6, clip_on=False,
                       transform=bg.transData)
            bg.text(kx + 0.062, y, text, fontsize=FS_TEXT, color=tc,
                    ha="left", va="center")

    rc = rb = RECIP_C
    key_at(top - 0.07, [("D", PAPER, rc, 0.9, "reciprocity", rc),
                        ("s", PAPER, INK, 0.9, "first-order $r$"),
                        ("o", PAPER, INK, 0.9, "second-order $\\rho$")])
    #: Each baseline under the column of the reading it belongs to: the
    #: shuffled graph is reciprocity's, the shuffled axon the first order's,
    #: the rewired graph the second order's. Named as Figure 2's
    #: manipulations: the shuffled graph is the synapse permutation, the
    #: shuffled axon the axon permutation, the rewired output the output
    #: rewiring.
    key_at(top - 0.19, [("D", rb, rb, 0, "synapse permutation", rc),
                        ("s", BASE_C, BASE_C, 0, "axon permutation"),
                        ("o", BASE_C, BASE_C, 0, "output rewiring")])
    return ax


# ------------------------------------------------------------------ panel d
C_FURN, C_XLAB = 0.42, 0.30

#: Panel d is monochrome, like a. Every point is ink and every label is ink;
#: what separates the families is SHAPE, not hue -- a triangle is a network;
#: a connectome is a's second-order pair, the hollow circle for the observed
#: graph and the small filled one for its rewired graph, since d's x axis is
#: exactly a's second order. A colour per kind of system was
#: tried and dropped: it took four hues to say what nine in-place labels
#: already say, and it put teal and purple into a figure whose other panels
#: had neither.
C_BP_C = INK
C_OBS_S = 18.0          # a connectome's observed circle
C_NULL_S = 0.75 * C_OBS_S   # its rewired circle, smaller, as in a
C_NET_S = 16.0          # a network's triangle
#: Connectome labels, (x, y, ha) in data units, each beside its own
#: marks and none crossing another's: the two flies along their tethers, which
#: run level from the rewired circle at the left to the observed one, MaleCNS
#: above its own and FlyWire below; MICrONS right of its circle; the worms
#: below and right of theirs.
C_LABEL = {"malecns": (0.21, 0.575, "center"),
           "flywire": (0.21, 0.455, "center"),
           "microns": (0.725, 0.478, "left"),
           "celegans_male": (0.625, 0.358, "left"),
           "celegans": (0.485, 0.282, "center")}


def panel_d(fig, bg, rect, d):
    """The two readings on one pair of axes.

    Networks in ink, the five connectomes of panel a in a's second-order
    colour and with a's second-order mark -- because the local axis here is
    exactly that statistic. Read there on adjacency, and read here against the
    eigenspace overlap of those same two Grams.

    They are not substitutes. ``local`` is the neuron-wise correlation of the
    two Grams' strict upper triangles; ``global`` is the overlap of their two
    leading eigenspaces, ``||U_k^T V_k||_F^2 / k``. The second is blind to the
    hidden basis and the first is not, which is why a system can sit well off
    the diagonal -- and why only the local reading needs something outside the
    network to fix what a neuron is.

    THE VERTICAL AXIS IS THE RAW OVERLAP, not the overlap rescaled by its own
    chance level. Rescaling put every system on one axis at the cost of hiding
    what was subtracted, and what was subtracted is the panel's only free
    parameter: chance is ``k/N`` exactly, and it is not the same for every
    system here -- 0.078 for the 128-unit networks and 0.004 to 0.123 across
    the five connectomes. What it costs is that the diagonal is no longer an
    equality -- on a rescaled axis 0 meant chance on both readings -- so it is
    drawn as a reference and the claims are made on ranks. The rescaled numbers stay in the caption.

    ``k`` IS THE PANEL'S FREE PARAMETER and the connectome labels carry it. It
    is the number of leading directions of ``G_out`` carrying HALF of that
    graph's own spectral mass, and the rewiring is read at the same ``k`` -- so
    ``k/N`` is identical on the two sides of every comparison the panel makes
    and cancels out of it. Half the mass, rather than the participation
    ratio: raw ``k`` is not comparable across substrates, 17 directions and
    531 are not the same choice, and the participation ratio lands at 68% of
    the worm's spectrum against 42% of MICrONS's, so the arms would not be
    making one choice. Half the mass is one choice everywhere.

    THE READING STILL DEPENDS ON IT, and strongly: every connectome's margin
    over its own rewiring falls as ``k`` grows. The margin is diluted, not
    inflated, by a large ``k`` -- the leading few directions are where a
    connectome differs from its rewiring -- so a near-zero margin at some
    ``k`` is a statement about that ``k`` and not a finding that the
    structure is absent. Supplementary Figure 5c reads ``S_k`` at every
    ``k``.
    """
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "d", "Local against global")
    top = y0 + h - PAD - LETTER_LINE
    L = x0 + PAD
    rd = d["readings"]
    by = {c["key"]: c for c in d["connectome"]}

    #: The plot fills the panel: from the letter line down to the x label's
    #: room, and from the y label's room to the panel's right edge.
    y_plot = y0 + PAD + C_XLAB
    ax = inset(fig, L + C_FURN, y_plot, x0 + w - PAD - 0.03 - (L + C_FURN),
               top - 0.04 - y_plot)
    #: Every label is placed by hand: a label that names the wrong point is
    #: worse than none. Networks are named beside their dots, (dx, dy, ha)
    #: from the point.
    pts = [("relu|trained", "ReLU", (-0.035, 0.0, "right")),
           ("sigmoid|trained", "sigmoid", (0.0, 0.055, "center")),
           ("identity|trained", "linear", (-0.035, 0.0, "right")),
           ("relu|dfa", "ReLU +DFA", (0.0, 0.05, "center"))]
    ax.axhline(0, color=HAIRLINE, lw=0.6, zorder=1)
    ax.axvline(0, color=HAIRLINE, lw=0.6, zorder=1)
    #: The equality line, y = x. On the absolute axis this is a REFERENCE, not
    #: a claim of agreement: the two readings do not share a zero, so the claim
    #: is made on RANKS, which survive either scaling.
    ax.plot([-0.3, 1.15], [-0.3, 1.15], color=HAIRLINE, lw=0.6,
            ls=(0, (2.0, 1.6)), zorder=1)

    #: NO CHANCE MARKS: chance is what two unrelated subspaces of this size
    #: would score, every system here clears it, and the demanding comparison
    #: is the degree-preserving rewiring. The chance levels are in the caption.
    for key, lab, (dx, dy, ha) in pts:
        v = rd[key]
        ax.scatter([v["local"]], [v["overlap"]], s=C_NET_S, marker="^",
                   zorder=5, linewidths=0, facecolor=C_BP_C,
                   edgecolor=C_BP_C)
        ax.text(v["local"] + dx, v["overlap"] + dy, lab, fontsize=FS_TEXT,
                color=INK, ha=ha, va="center")
    #: The connectomes, on the same axes and the same matrix as a: local is
    #: a's second order on adjacency, global the eigenspace overlap of those
    #: same two Grams over those same cells. a's hollow circle, tethered
    #: to a's small filled circle for the same rewiring.
    for c in d["connectome"]:
        #: Means over the same 200 samples as a, each sample read on both
        #: axes and against its own rewiring, with the sds as crosses.
        nx, ny = c["r2_A_null_mean"], c["g_overlap_rewired_mean"]
        ox, oy = c["r2_A_mean"], c["g_mean"]
        ax.errorbar([nx], [ny], xerr=[c["r2_A_null_sd"]],
                    yerr=[c["g_overlap_rewired_sd"]], fmt="none",
                    ecolor=REWIRE_C, elinewidth=0.5, capsize=0, zorder=3)
        ax.errorbar([ox], [oy], xerr=[c["r2_A_sd"]], yerr=[c["g_sd"]],
                    fmt="none", ecolor=INK, elinewidth=0.5, capsize=0,
                    zorder=3)
        ax.plot([nx, ox], [ny, oy], color=MUTED, lw=0.55, alpha=0.7, zorder=2)
        ax.scatter([nx], [ny], s=C_NULL_S,
                   marker="o", facecolor=REWIRE_C, edgecolor=REWIRE_C,
                   linewidths=0, zorder=4)
        ax.scatter([ox], [oy], s=C_OBS_S, marker="o",
                   facecolor=PAPER, edgecolor=INK, linewidths=0.9, zorder=5)
    #: Each connectome is named beside its own marks (``C_LABEL``).
    for key, (tx, ty, ha) in C_LABEL.items():
        if key not in by:
            continue
        #: The name only: the test of the global reading against the rewired
        #: graph's is the caption's, so the panel is not read as a test.
        ax.text(tx, ty, SHORT[key],
                fontsize=FS_TEXT, color=INK, ha=ha, va="center",
                linespacing=0.95)

    #: The key, in the upper left, the region no system occupies: one entry
    #: per kind of mark, two of them a's.
    for i, (mk, fc, ec, lw, s, text) in enumerate(
            (("^", C_BP_C, C_BP_C, 0, C_NET_S - 2.0, "network"),
             ("o", PAPER, INK, 0.9, 14, "connectome"),
             ("o", REWIRE_C, REWIRE_C, 0, C_NULL_S, "output rewiring"))):
        ky = 0.945 - i * 0.072
        ax.scatter([0.045], [ky], s=s, marker=mk, facecolor=fc,
                   edgecolor=ec, linewidths=lw, zorder=6)
        ax.text(0.085, ky, text, fontsize=FS_TEXT, color=INK, ha="left",
                va="center")

    ax.set_xlim(*ALIGN_LIM)
    ax.set_ylim(*ALIGN_LIM)
    ax.set_xticks(list(ALIGN_TICKS))
    ax.set_yticks(list(ALIGN_TICKS))
    #: ``size=FS_TEXT`` for the reason tidy's docstring gives: the y label
    #: carries subscripts, and mathtext sets those at 0.75 of the base, so at
    #: the default FS_SMALL they would emit 4.5 pt glyphs -- under the 5 pt
    #: floor. At FS_TEXT they land at 5.25.
    #: Named by its symbol, S_k, which the caption and Supplementary Figure 5
    #: define and sweep over k.
    tidy(ax, xlabel=r"second-order alignment $\rho$",
         ylabel=r"subspace alignment $S_k$",
         size=FS_TEXT)


#: The two plots share their y axis, so the right one carries no tick labels.
S_XLAB, S_GAP = 0.30, 0.06
#: The marginal strips: depth, and the air between a strip and its plot.
S_MARG, S_MGAP = 0.20, 0.03
#: Shared-partner counts are small integers, so each pair is jittered
#: uniformly within its own count (display only), by up to half a count so
#: neighbouring counts meet without a gap.
S_JITTER = 0.5
#: Every qualifying pair is drawn (about 34,000 and 13,000). That many overlap
#: into a solid block at the lower left, so each point is shaded by how many
#: points share its cell of an ``S_BINS`` x ``S_BINS`` grid -- ``S_LIGHT`` of
#: the way from paper to its colour for a lone point, its full colour for the
#: densest cell, on a log scale -- and the densest are drawn last.
S_BINS = 150
S_LIGHT = 0.18


def jittered(v, rng):
    """log10(1 + count), each count spread uniformly over its own unit for
    display: a count c over [c - 1/2, c + 1/2), zero over [0, 1/2), so no
    point falls below the axes' 0."""
    u = rng.uniform(-S_JITTER, S_JITTER, len(v))
    return np.log10(1 + v + np.where(v == 0, np.abs(u), u))


def scatter_rho(x, y):
    """The graded rho: on log(1 + entry) over the pairs sharing a partner on
    both sides, the pairs a scatter draws, so the pairs sharing an input and
    no output do not lay a stripe along G_out = 0. nan for fewer than three,
    or for no spread in either."""
    share = (x > 0) & (y > 0)
    x, y = np.log1p(x[share]), np.log1p(y[share])
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def cell_counts(x, y, edges):
    """How many points share each point's cell of the ``edges`` grid."""
    h, _, _ = np.histogram2d(x, y, bins=(edges, edges))
    n = len(edges) - 2
    i = np.clip(np.searchsorted(edges, x) - 1, 0, n)
    k = np.clip(np.searchsorted(edges, y) - 1, 0, n)
    return h[i, k]


def shaded(ax, x, y, counts, top, col, size):
    """Every point, shaded by its cell's count against ``top`` (the largest
    count of the plots being compared), the densest drawn last."""
    o = np.argsort(counts, kind="stable")
    t = S_LIGHT + (1 - S_LIGHT) * np.log(counts[o]) / np.log(top)
    paper, c = np.asarray(to_rgb(PAPER)), np.asarray(to_rgb(col))
    ax.scatter(x[o], y[o], s=size, c=paper + t[:, None] * (c - paper),
               linewidths=0, rasterized=True)


def _scatter_data():
    """Pairs sharing a partner on both sides, jittered, log scale, and the
    graded rho over them (``scatter_rho``).

    The rewiring keeps every input, so the pairs sharing an input are the
    same in the observed and the rewired graph; those also sharing an output
    are not, which is b's half of the reading.
    """
    z = np.load(os.path.join(_ROOT, "processed", "fig7",
                             "fig7_scatter.npz"))
    rng = np.random.default_rng(0)
    out = {}
    for t in ("obs", "rew"):
        x, y = z[f"{t}_x"].astype(float), z[f"{t}_y"].astype(float)
        keep = (x > 0) & (y > 0)
        x, y = x[keep], y[keep]
        out[t] = (jittered(x, rng), jittered(y, rng), scatter_rho(x, y))
    return out


def panel_c(fig, bg, rect, d):
    """FlyWire's second order pair by pair, observed and rewired.

    Each dot is one cell pair, placed by how many presynaptic (x) and
    postsynaptic (y) partners the two cells share, on the log scale the
    readings use -- left in the observed graph, right in the rewired graph
    panel a reads it against (sample 0 of the 200). Every pair sharing at
    least one partner on each side is drawn (see :func:`_scatter_data`). In the observed graph the cloud
    runs along the diagonal out to pairs sharing about a hundred partners on
    both sides; rewired, it is compressed to the lower left. ``rewired.py``
    holds all five connectomes.
    """
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "c", "How much, when they share")
    xy = _scatter_data()
    #: The plots start right of the y label, clear of the letter, so they
    #: may rise into the letter's line.
    top = y0 + h - PAD - 0.06
    L, R = x0 + PAD, x0 + w - PAD
    y_plot = y0 + PAD + S_XLAB
    #: Each scatter carries its marginal distributions in strips ``S_MARG``
    #: deep along its top and right edges, ``S_MGAP`` clear of it.
    m = S_MARG + S_MGAP
    gap = S_GAP
    side = min(top - 0.04 - y_plot - m,
               (R - L - A_FURN - gap - 0.03 - 2 * m) / 2.0)
    #: The pair centred in the width right of the y label's room.
    gx = L + A_FURN
    gx += ((R - 0.03 - gx) - (2 * (side + m) + gap)) / 2.0
    y_plot += ((top - 0.04 - y_plot) - side - m) / 2.0
    lo = 0.0
    hi = 1.04 * max(max(v[0].max(), v[1].max()) for v in xy.values())
    bins = np.linspace(lo, hi, 40)
    #: One height scale for all four strips, so observed and rewired compare.
    dens = [np.histogram(v[j], bins=bins, density=True)[0]
            for v in xy.values() for j in (0, 1)]
    dmax = 1.08 * max(dd.max() for dd in dens)
    #: One shading scale for both plots, so observed and rewired compare.
    grid = np.linspace(lo, hi, S_BINS + 1)
    counts = {t: cell_counts(v[0], v[1], grid) for t, v in xy.items()}
    top_n = max(c.max() for c in counts.values())
    for k, (t, name) in enumerate((("obs", "observed"),
                                   ("rew", "output rewiring"))):
        px = gx + k * (side + m + gap)
        for j, (mx, my, mw, mh, vert) in enumerate((
                (px, y_plot + side + S_MGAP, side, S_MARG, False),
                (px + side + S_MGAP, y_plot, S_MARG, side, True))):
            mg = inset(fig, mx, my, mw, mh)
            hv, _ = np.histogram(xy[t][j], bins=bins, density=True)
            if vert:
                mg.fill_betweenx(bins[:-1], 0, hv, step="post", color=MUTED,
                                 alpha=0.55, linewidth=0)
                mg.set_ylim(lo, hi)
                mg.set_xlim(0, dmax)
            else:
                mg.fill_between(bins[:-1], 0, hv, step="post", color=MUTED,
                                alpha=0.55, linewidth=0)
                mg.set_xlim(lo, hi)
                mg.set_ylim(0, dmax)
            mg.set_axis_off()
        ax = inset(fig, px, y_plot, side, side)
        shaded(ax, xy[t][0], xy[t][1], counts[t], top_n, INK, 1.2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        #: Same ticks on both axes, so the diagonal reads as one.
        ticks = np.arange(0.0, hi, 0.5)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        tidy(ax, xlabel=r"log$_{10}$(1 + $G_{in}$)",
             ylabel=r"log$_{10}$(1 + $G_{out}$)" if k == 0 else None)
        ax.tick_params(labelsize=FS_SMALL)
        if k:
            ax.tick_params(labelleft=False)
        label = ("FlyWire, %s\n$\\rho_{\\mathrm{share}}$ = %.2f"
                 % (name, xy[t][2]))
        #: No mark: rho_share's per-sample test is in Supplementary Table 1
        #: and on Supplementary Figure 6c.
        ax.text(0.03, 0.97, label,
                transform=ax.transAxes, fontsize=FS_TEXT, color=INK,
                ha="left", va="top", zorder=5,
                bbox=dict(facecolor=PAPER, edgecolor="none", alpha=0.85,
                          pad=1.0))


# ------------------------------------------------------------------ panel b


def binary_points(share, rng):
    """Every pair of a sample as a point of the yes-or-no plane: shares an
    input (x) and shares an output (y), 0 or 1, each pair spread uniformly
    over its own cell (display only). ``share`` is ``rewired.sharing``'s."""
    xs, ys = [], []
    for key, (cx, cy) in (("neither", (0, 0)), ("input_only", (1, 0)),
                          ("output_only", (0, 1)), ("both", (1, 1))):
        m = share[key]
        xs.append(cx + rng.uniform(-B_HALF, B_HALF, m))
        ys.append(cy + rng.uniform(-B_HALF, B_HALF, m))
    return np.concatenate(xs), np.concatenate(ys)


def panel_b(fig, bg, rect, d):
    """Whether pairs share: FlyWire's sample 0, observed and rewired.

    Every pair is drawn in the yes-or-no plane -- shares an input, shares an
    output -- spread over its cell and shaded by how many pairs lie near it,
    as in c; each cell carries its count and each plot its graph's rho_son
    (the phi coefficient), the
    correlation of the two yes-or-no's. The yes-or-no half of a's second
    order: over every pair, 99% of them sharing nothing, a's rho is mostly
    this. c is the other half."""
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "b", "Whether pairs share")
    sc = d["scatter"]
    rng = np.random.default_rng(0)
    pts = {t: binary_points(sc[t]["share"], rng) for t in ("obs", "rew")}
    top = y0 + h - PAD - 0.06
    y_plot = y0 + PAD + S_XLAB
    L, R = x0 + PAD + A_FURN, x0 + w - PAD - 0.03
    side = min(top - 0.04 - y_plot, (R - L - S_GAP) / 2.0)
    y_plot += ((top - 0.04 - y_plot) - side) / 2.0
    lo, hi = -0.5, 1.5
    grid = np.linspace(lo, hi, S_BINS + 1)
    counts = {t: cell_counts(v[0], v[1], grid) for t, v in pts.items()}
    top_n = max(c.max() for c in counts.values())
    for k, (t, name) in enumerate((("obs", "observed"),
                                   ("rew", "output rewiring"))):
        ax = inset(fig, L + k * (side + S_GAP), y_plot, side, side)
        shaded(ax, pts[t][0], pts[t][1], counts[t], top_n, INK, 0.25)
        share = sc[t]["share"]
        for key, (cx, cy) in (("neither", (0, 0)), ("input_only", (1, 0)),
                              ("output_only", (0, 1)), ("both", (1, 1))):
            ax.text(cx, cy, f"{share[key]:,}", fontsize=FS_SMALL, color=INK,
                    ha="center", va="center", zorder=6,
                    bbox=dict(facecolor=PAPER, edgecolor="none", alpha=0.85,
                              pad=0.6))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["no", "yes"])
        ax.set_yticklabels(["no", "yes"])
        tidy(ax, xlabel="shares an input",
             ylabel="shares an output" if k == 0 else None)
        ax.tick_params(labelsize=FS_SMALL)
        if k:
            ax.tick_params(labelleft=False)
        bg.text(L + k * (side + S_GAP), y_plot + side + 0.03,
                #: rho_son, "shares or not": Pearson on the two 0/1
                #: readings, the phi coefficient.
                f"FlyWire, {name}\n$\\rho_{{\\mathrm{{son}}}}$ = "
                f"{share['phi']:.2f}",
                fontsize=FS_TEXT, color=INK, ha="left", va="bottom")


#: Panel b's cells: each pair is spread over +-``B_HALF`` of its 0 or 1.
B_HALF = 0.42


def panel_a(fig, bg, rect, d):
    """Connectomes: the three readings on adjacency, against their baselines."""
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "a", "So is a worm and a fly neuron")
    #: Stars only: the effect sizes are the Methods'. Reciprocity on its own
    #: right-hand axis, in its own colour; the first and second order on the
    #: main one, "feedforward alignment" from 0.0 to 1.0. The baselines' sd
    #: below zero is drawn unclipped.
    _a_readings(fig, bg, rect, d, ylim=(0.0, 1.0),
                ylabel="feedforward alignment")


# ------------------------------------------------------------------ assembly
SPEC = (("a", panel_a, R_A), ("b", panel_b, R_B),
        ("c", panel_c, R_C), ("d", panel_d, R_D))


def save(fig, folder, stem):
    os.makedirs(folder, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(folder, f"{stem}.{ext}"), dpi=RASTER_EPI)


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
    build_composite(load())


if __name__ == "__main__":
    build()
