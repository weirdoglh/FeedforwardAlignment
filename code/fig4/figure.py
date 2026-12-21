"""Figure 4 -- local and global alignment under a change of basis.

    python code/fig4/orbit.py       # once (panel d)
    python code/fig4/prepare.py     # once (panel b; needs orbit.json)
    python code/fig4/figure.py

**a** The conjugate change of basis of one hidden layer, ``W_pre -> Q W_pre``,
``W_post -> W_post Q^T`` with ``Q`` orthonormal: through a linear activation
``Q^T`` undoes ``Q`` and the function is the same; through a nonlinearity it
cannot. **b** The pair of similarity matrices of one trained network in four
bases -- its own, a random rotation, and the two ends of ``orbit.py``'s search --
with the local alignment and the accuracy under each. **c** What each global
notion (KA, the commutator J, the top-k subspace overlap S_k) asks of
the two similarity matrices: four toy relations, G_out written in G_in's
eigenbasis, with the notions that are perfect for each shaded. **d** The
searched orbit: global KA and test accuracy against the local alignment, mean
and s.d. over ten seeds, with the neuron basis and panel b's points marked.

Colour means one thing each across the four panels: orange is the change of
basis Q, blue is G_in and red G_out. Everything else is ink, except the three
activations in d, which take colours used nowhere else in the figure.

Reads ``processed/fig4/fig4.{json,npz}`` and
``processed/fig4/orbit.json``.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from fig2 import figure as F2                                    # noqa: E402
from fig5 import figure as F5                                    # noqa: E402
from style import (ACC_LIM, ACC_TICKS, ALIGN_LIM, ALIGN_TICKS,   # noqa: E402
                   CMAP_IN, CMAP_OUT, EMPTY, FS_SMALL, FS_TEXT, HAIRLINE,
                   IN_C, INK, LETTER_LINE, MUTED, OUT_C, PAD, PAPER, bare,
                   canvas, inset, panel, use_paper_style, validate)

DATA = os.path.join(_ROOT, "processed", "fig4", "fig4.json")
NPZ = os.path.join(_ROOT, "processed", "fig4", "fig4.npz")
ORBIT = os.path.join(_ROOT, "processed", "fig4", "orbit.json")
OUT = os.path.join(_ROOT, "figures", "main")
STEM = "Fig4"

MM = 1.0 / 25.4
#: Two rows: the chains (a) and the global notions (c) over the matrices (b)
#: and the orbit (d).
LEFT_W, RIGHT_W = 112.0, 68.0
TOP_H, BOT_H = 38.0, 70.0
FIG_W, FIG_H = (LEFT_W + RIGHT_W) * MM, (TOP_H + BOT_H) * MM
#: The top row splits on its own: the chains (a) need less width than the
#: matrices under them, and the table (c) more than the orbit under it.
A_W = 85.0
R_A = (0.0, BOT_H * MM, A_W * MM, TOP_H * MM)
R_B = (0.0, 0.0, LEFT_W * MM, BOT_H * MM)
#: The right column splits on its own too: the table (c)
#: ends well above TOP_H, so d takes the rest -- it carries two strips, each
#: under its own key.
C_H = 34.5
R_C = (A_W * MM, (TOP_H + BOT_H - C_H) * MM,
       (LEFT_W + RIGHT_W - A_W) * MM, C_H * MM)
R_D = (LEFT_W * MM, 0.0, RIGHT_W * MM, (TOP_H + BOT_H - C_H) * MM)

#: The basis change, in Figure 3's accent for "what the experimenter does".
#: Orange means Q and nothing else in this figure.
Q_C = "#d98a2b"
#: The activations, in panel d only. Figure 5's sigmoid is blue, which here is
#: G_in's colour, so sigmoid is ink; linear and ReLU keep Figure 5's colours,
#: neither of which means anything else in this figure.
ACT_C = {"identity": F5.ACT_C["identity"], "relu": F5.ACT_C["relu"],
         "sigmoid": INK}


# ------------------------------------------------------------------ panel a
#: One hidden layer as a chain of operations, input to output. Each box is one
#: operation; the hidden layer's change of basis is the pair ``Q`` / ``Q^T``
#: either side of the activation, so a box's neighbours are what it acts on.
A_BOX_W, A_BOX_H, A_ARR = 0.32, 0.20, 0.15
A_ROW_DY = 0.56                # pitch of the two chains
A_LAB_W = 0.66                 # the row name column
T = r"^{\mathrm{T}}"


def _box(bg, x, cy, text, edge, fill=PAPER, w=A_BOX_W, color=None):
    bg.add_patch(FancyBboxPatch((x, cy - A_BOX_H / 2), w, A_BOX_H,
                                boxstyle="round,pad=0,rounding_size=0.03",
                                linewidth=0.8, edgecolor=edge,
                                facecolor=fill, zorder=4))
    if text:
        bg.text(x + w / 2, cy, text, fontsize=FS_TEXT, color=color or edge,
                ha="center", va="center", zorder=5)


def _arrow(bg, x0, x1, cy, color=INK):
    bg.add_patch(FancyArrowPatch((x0, cy), (x1, cy), arrowstyle="-|>",
                                 mutation_scale=5, linewidth=0.7, color=color,
                                 shrinkA=0, shrinkB=0, zorder=3))


def _bracket(bg, x0, x1, y, text, color, up=True):
    """A square bracket over (or under) a run of boxes, with its reading."""
    t = 0.05 if up else -0.05
    bg.plot([x0, x0, x1, x1], [y, y + t, y + t, y], color=color, lw=0.7,
            solid_capstyle="butt", zorder=3)
    bg.text((x0 + x1) / 2, y + t + (0.03 if up else -0.03), text,
            fontsize=FS_TEXT, color=color, ha="center",
            va="bottom" if up else "top")


def _chain(bg, x, cy, acts, name, verdict, colour=INK):
    """``W_in -> Q -> phi -> Q^T -> W_out`` for one family (named as in
    Figure 3)."""
    bg.text(x, cy, name, fontsize=FS_TEXT, color=colour, fontweight="bold",
            ha="left", va="center")
    cx = x + A_LAB_W
    xs = {}
    for n, (key, text, edge) in enumerate(
            (("pre", "$W_{in}$", INK), ("q", "$Q$", Q_C), ("phi", None, INK),
             ("qt", "$Q%s$" % T, Q_C), ("post", "$W_{out}$", INK))):
        if n:
            _arrow(bg, cx, cx + A_ARR, cy)
            cx += A_ARR
        _box(bg, cx, cy, text, edge)
        if key == "phi":
            # The activation drawn as itself, in its colour in panel d; two
            # of them side by side for the nonlinear row.
            g = A_BOX_H * (0.62 if len(acts) == 1 else 0.50)
            gap = 0.04
            span = len(acts) * g + (len(acts) - 1) * gap
            gx = cx + (A_BOX_W - span) / 2
            for a in acts:
                F5._glyph(bg, gx, cy - g / 2, g, a, ACT_C[a])
                gx += g + gap
        xs[key] = cx
        cx += A_BOX_W
    # What Q, phi, Q^T compose to: the activation itself, or something new.
    _bracket(bg, xs["q"], xs["qt"] + A_BOX_W, cy + A_BOX_H / 2 + 0.02,
             verdict, INK)
    return xs, cx


#: What the global notions mean. Every global notion is unchanged by a common
#: rotation, so it can only depend on how the two matrices' eigenvectors and
#: eigenvalues relate -- which is what writing G_out in G_in's eigenbasis
#: shows (G_in is then diagonal). Four toy relations on six units, and for
#: each the three readings, each notion a distinct measure: it is "perfect"
#: (shaded) on the rows whose relation it checks. KA checks for
#: proportional matrices; J (the commutator, 0 is perfect) for a shared
#: eigenbasis; S_k for a shared top-k space (k = 2 here).
G_LAM_IN = (6.0, 4.0, 2.0, 1.2, 0.7, 0.4)
G_K = 2
G_MAT, G_PITCH = 0.24, 0.27
G_LAB_W, G_VAL_W = 1.00, 0.42
G_ULAB_W = 0.0                 # no side column: the label sits over the heatmaps
G_COLS = (("KA", "ka"), ("$J$", "comm"),
          ("$S_{%d}$" % G_K, "overlap"))


def _rot(n, seed):
    """A Haar-random rotation in SO(n), the same on every machine.

    QR of a seeded Gaussian matrix, with R's diagonal made positive -- which
    makes the factorisation unique, so the LAPACK build cannot flip a column
    -- and one column flipped if needed to land in SO(n). Not
    ``scipy.stats.special_ortho_group``, whose draw for a given seed changes
    between scipy versions and would move the toy readings in panel c, and
    with them the table in the Methods.
    """
    Q, R = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def _global_cases():
    """``[(label, G_out)]`` in G_in's eigenbasis, one per relation."""
    Gi = np.diag(G_LAM_IN)
    c, s_ = np.cos(np.pi / 4), np.sin(np.pi / 4)
    R2 = np.array([[c, -s_], [s_, c]])
    top = R2 @ np.diag([5.0, 3.0]) @ R2.T
    rest = _rot(4, 2) @ np.diag([1.5, 1.0, 0.6, 0.3]) @ _rot(4, 2).T
    block = np.zeros((6, 6))
    block[:2, :2], block[2:, 2:] = top, rest
    return Gi, (("proportional", 0.5 * Gi),
                ("same eigenvectors", np.diag([3.0, 5.0, 0.5, 2.0, 1.0, 0.3])),
                ("same top-%d space" % G_K, block),
                ("unrelated", _rot(6, 5) @ np.diag([5.0, 3.0, 1.5, 1.0, 0.6,
                                                    0.3]) @ _rot(6, 5).T))


def _perfect(key, v):
    return abs(v) < 5e-3 if key == "comm" else v > 1 - 5e-3


def _global_notions(fig, bg, x0, top):
    """The table, from ``x0`` at ``top``; returns its right end."""
    from lib import alignment as AL
    Gi, cases = _global_cases()
    x_mat = x0 + G_ULAB_W
    x_lab = x_mat + G_MAT + 0.06
    x_val = x_lab + G_LAB_W
    y_head = top - 0.02
    # The notions' names on the letter's line, clear of the letter.
    for c, (name, key) in enumerate(G_COLS):
        bg.text(x_val + G_VAL_W * (c + 0.5), y_head, name, fontsize=FS_SMALL,
                color=INK, ha="center", va="top")
    y = y_head - 0.17
    # What the heatmaps are, over their column on the names' line.
    bg.text(x_mat + G_MAT / 2, y_head, r"$U_{in}%s G_{out}\,U_{in}$" % T,
            fontsize=FS_SMALL, color=INK, ha="center", va="top")
    for label, Go in cases:
        ax = inset(fig, x_mat, y - G_MAT, G_MAT, G_MAT)
        # Grey, not G_out's red: these are toys, and red here would read as
        # panel b's trained G_out.
        ax.imshow(np.abs(Go), cmap="Greys", vmin=0.0,
                  vmax=float(np.abs(Go).max()), interpolation="nearest")
        bare(ax)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.4)
            sp.set_color(HAIRLINE)
        cy = y - G_MAT / 2
        bg.text(x_lab, cy, label, fontsize=FS_SMALL, color=INK, ha="left",
                va="center")
        r = AL.ladder(Gi, Go, G_K)
        for c, (_, key) in enumerate(G_COLS):
            v = r[key]
            cx = x_val + G_VAL_W * (c + 0.5)
            ok = _perfect(key, v)
            if ok:
                bg.add_patch(FancyBboxPatch(
                    (cx - G_VAL_W / 2 + 0.03, cy - 0.065), G_VAL_W - 0.06,
                    0.13, boxstyle="round,pad=0,rounding_size=0.02",
                    facecolor=EMPTY, edgecolor="none", zorder=2))
            bg.text(cx, cy, "%.2f" % abs(v), fontsize=FS_SMALL,
                    color=INK if ok else MUTED, ha="center", va="center",
                    fontweight="bold" if ok else "normal", zorder=3)
        y -= G_PITCH
    return x_val + G_VAL_W * len(G_COLS)


def panel_a(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "a")
    top = y0 + h - PAD
    # The two chains and their brackets, centred in the panel's height.
    span = 0.28 + A_ROW_DY + A_BOX_H / 2
    cy1 = top - LETTER_LINE - ((top - LETTER_LINE - (y0 + PAD)) - span) / 2 \
        - 0.28
    cy2 = cy1 - A_ROW_DY
    chain_w = A_LAB_W + 5 * A_BOX_W + 4 * A_ARR
    left = x0 + (w - chain_w) / 2
    _chain(bg, left, cy1, ("identity",), "linear",
           r"$Q%s \varphi(Q\,\cdot) = \varphi$:  same function" % T)
    xs, _ = _chain(bg, left, cy2, ("relu", "sigmoid"), "nonlinear",
                   r"$Q%s \varphi(Q\,\cdot) \neq \varphi$:  different function"
                   % T)
    # The constraint on Q, on the letter's line over the chains.
    q_mid = (xs["q"] + xs["qt"] + A_BOX_W) / 2
    bg.text(q_mid, top, r"$Q$ orthonormal:  $Q%s Q = I$" % T,
            fontsize=FS_TEXT, color=Q_C, ha="center", va="top")


def panel_c(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "c")
    tw = G_ULAB_W + G_MAT + 0.06 + G_LAB_W + G_VAL_W * len(G_COLS)
    _global_notions(fig, bg, x0 + (w - tw) / 2, y0 + h - PAD)


# ------------------------------------------------------------------ panel b
#: Four bases across, the two Grams down. Each matrix is all 128 units,
#: ordered by its own G_in's leading eigenvector (a relabelling, which neither
#: reading sees), with the diagonal blanked: rho is read off the diagonal, and
#: on a shared ramp the diagonal would take the whole range.
B_SIZE, B_PITCH = 0.80, 1.02
B_LAB_W = 0.34
B_HEAD = 0.30
B_ROW_GAP = 0.05
#: The headings carry panel d's markers, so a column here and a point there
#: are read as the same network: the filled dot is the neuron basis, the open
#: squares the two searched bases.
COLS = (("neuron", "neuron basis", "$Q = I$", "o"),
        ("random", "random", "Haar-random $Q$", None),
        ("max", "searched", r"$\rho$ max", "s"),
        ("min", "searched", r"$\rho$ min", "s"))


def _order(G_in):
    """Units ordered by the leading eigenvector of G_in's off-diagonal part.

    A relabelling, so neither reading moves. The off-diagonal part rather than
    the whole Gram, because in a searched basis the diagonal holds most of the
    mass and its leading eigenvector is then just the largest unit.
    """
    off = G_in - np.diag(np.diag(G_in))
    lead = np.linalg.eigh(off)[1][:, -1]
    return np.argsort(lead * np.sign(lead.sum() or 1.0))


def _gram(ax, M, cmap):
    """Off-diagonal entries coloured by their rank within the matrix.

    Rank, not value: a searched basis moves most of each Gram's mass onto the
    diagonal (up to 93%), and what is left off it is a near-constant field
    with small variation. On a value scale that reads as one flat tone; on a
    rank scale every matrix spends the whole ramp, so the eye compares the
    *pattern* of G_in with that of G_out -- which is what rho correlates.
    """
    n = M.shape[0]
    off = M.astype(float).copy()
    iu = ~np.eye(n, dtype=bool)
    ranks = np.empty(iu.sum())
    ranks[np.argsort(off[iu])] = np.linspace(0.0, 1.0, iu.sum())
    off[iu] = ranks
    off[~iu] = np.nan
    cm = cmap.copy()
    cm.set_bad(EMPTY)
    ax.imshow(off, cmap=cm, vmin=0.0, vmax=1.0, interpolation="nearest")
    n = M.shape[0]
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    bare(ax)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)
        sp.set_color(HAIRLINE)


def panel_b(fig, bg, rect, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "b")
    m = np.load(NPZ)
    n_c = len(COLS)
    block_w = B_LAB_W + (n_c - 1) * B_PITCH + B_SIZE
    xl = x0 + (w - block_w) / 2 + B_LAB_W
    top = y0 + h - PAD - LETTER_LINE
    y_in = top - B_HEAD - B_SIZE
    y_out = y_in - B_ROW_GAP - B_SIZE
    for y, lab, colour in ((y_in, "$G_{in}$", IN_C),
                           (y_out, "$G_{out}$", OUT_C)):
        bg.text(xl - 0.06, y + B_SIZE / 2, lab, fontsize=FS_TEXT,
                color=colour, ha="right", va="center")
    for k, (key, name, sub, mark) in enumerate(COLS):
        x = xl + k * B_PITCH
        cx = x + B_SIZE / 2
        # The heading: once per column, except "searched", which is said once
        # in the middle of its two columns.
        if key == "max":
            bg.text(cx + B_PITCH / 2, top - 0.01, name, fontsize=FS_TEXT,
                    color=Q_C, ha="center", va="top")
        elif key != "min":
            bg.text(cx, top - 0.01, name, fontsize=FS_TEXT,
                    color=Q_C if k else INK, ha="center", va="top",
                    fontweight="bold" if k == 0 else "normal")
        bg.text(cx, top - 0.15, sub, fontsize=FS_SMALL, color=MUTED,
                ha="center", va="top")
        # Panel d's marker for the same network, beside the line that names
        # it: the neuron basis's dot by its heading, the searched ends'
        # squares by "rho max" / "rho min".
        if mark:
            filled = mark == "o"
            label, size, y_m = ((name, FS_TEXT, top - 0.065) if filled
                                else (sub, FS_SMALL, top - 0.20))
            tw = F5.text_width(fig, label, size)
            bg.scatter([cx - tw / 2 - 0.07], [y_m], s=14 if filled else 12,
                       marker=mark,
                       facecolor=ACT_C["relu"] if filled else PAPER,
                       edgecolor=PAPER if filled else ACT_C["relu"],
                       linewidths=0.7 if filled else 0.8, zorder=6)
        gi, go = m[f"{key}_G_in"], m[f"{key}_G_out"]
        o = _order(gi)
        _gram(inset(fig, x, y_in, B_SIZE, B_SIZE), gi[np.ix_(o, o)], CMAP_IN)
        _gram(inset(fig, x, y_out, B_SIZE, B_SIZE), go[np.ix_(o, o)],
              CMAP_OUT)
        # Both lines are the mean and s.d. over the ten search seeds, each put
        # through its own four bases (``prepare.py --seeds``); the matrices
        # are the one network drawn.
        s_ = d["over_seeds"][key]
        y = y_out - 0.05
        for line, colour in ((r"$\rho$ = %+.3f $\pm$ %.3f"
                              % (s_["rho_mean"], s_["rho_sd"]), INK),
                             (r"test acc %.1f $\pm$ %.1f%%"
                              % (s_["acc_mean"], s_["acc_sd"]), INK)):
            bg.text(x + B_SIZE / 2, y, line, fontsize=FS_SMALL, color=colour,
                    ha="center", va="top")
            y -= 0.12
    # The neuron basis is the one training wrote; the three to its right are
    # the same layer rewritten by Q. A rule under the headings says so.
    xa = xl + B_PITCH - (B_PITCH - B_SIZE) / 2
    bg.plot([xa, xa], [y_out - 0.30, top], color=HAIRLINE, lw=0.6,
            zorder=1)


# ------------------------------------------------------------------ panel d
#: The two orbit strips, each under its own key. Top: the three global
#: readings of the ReLU networks -- flat by construction, since none of them
#: sees the basis (the control). Bottom: accuracy for the three activations,
#: which is what the activation decides.
D_FURN, D_RIGHT = 0.36, 0.08
D_KEY2_H, D_KA_H, D_GAP, D_XLAB = 0.32, 0.72, 0.07, 0.30
#: The global readings on the top strip, each in ReLU's colour and told
#: apart by its dash. J runs the other way (0 is perfect); S at the
#: readout's k (G_out has rank 10).
D_GLOBAL = (("ka", "KA", "-"), ("comm", "$J$", (0, (3.0, 1.6))),
            ("s_k", "$S_{10}$", (0, (0.9, 1.3))))


def _key_line(bg, x, y, w, ls, colour):
    bg.plot([x, x + w], [y, y], color=colour, lw=1.1, ls=ls,
            solid_capstyle="butt", dash_capstyle="butt")


def panel_d(fig, bg, rect, d4, d):
    x0, y0, w, h = rect
    panel(bg, x0, y0, w, h, "d")
    px = x0 + PAD + D_FURN
    pw = w - 2 * PAD - D_FURN - D_RIGHT
    top = y0 + h - PAD - LETTER_LINE
    # The top key on the letter's line, as panel c's names are.
    y_key1 = top + LETTER_LINE / 2
    y_ka = top - 0.06 - D_KA_H
    y_key2 = y_ka - D_GAP - D_KEY2_H
    y_acc = y0 + PAD + D_XLAB
    acc_h = y_key2 - 0.03 - y_acc
    order = [a for a in F5.LEGEND_ACTS if a in d4["orbit"]]
    relu = d4["orbit"]["relu"]
    rc = ACT_C["relu"]

    # Top key: ReLU, then the three readings by their dash.
    g, sep, seg = 0.13, 0.10, 0.20
    parts = [g + 0.04 + F5.text_width(fig, F5.ACT_N["relu"], FS_SMALL)]
    parts += [seg + 0.04 + F5.text_width(fig, lab, FS_SMALL)
              for _, lab, _ in D_GLOBAL]
    kx = px + pw / 2 - (sum(parts) + sep * (len(parts) - 1)) / 2
    F5._glyph(bg, kx, y_key1 - g / 2, g, "relu", rc)
    bg.text(kx + g + 0.04, y_key1, F5.ACT_N["relu"], fontsize=FS_SMALL,
            color=rc, ha="left", va="center")
    kx += parts[0] + sep
    for (key, lab, ls), kw in zip(D_GLOBAL, parts[1:]):
        _key_line(bg, kx, y_key1, seg, ls, rc)
        bg.text(kx + seg + 0.04, y_key1, lab, fontsize=FS_SMALL, color=INK,
                ha="left", va="center")
        kx += kw + sep

    # Bottom key: each activation drawn as itself, and under it the dot.
    widths = [g + 0.04 + F5.text_width(fig, F5.ACT_N[a], FS_SMALL)
              for a in order]
    yk = y_key2 + D_KEY2_H * 3 / 4
    kx = px + pw / 2 - (sum(widths) + sep * (len(order) - 1)) / 2
    for a, kw in zip(order, widths):
        F5._glyph(bg, kx, yk - g / 2, g, a, ACT_C[a])
        bg.text(kx + g + 0.04, yk, F5.ACT_N[a], fontsize=FS_SMALL,
                color=ACT_C[a], ha="left", va="center")
        kx += kw + sep
    lab = "neuron basis ($Q = I$)"
    lw_ = 0.10 + F5.text_width(fig, lab, FS_SMALL)
    kx = px + pw / 2 - lw_ / 2
    yk = y_key2 + D_KEY2_H / 4
    bg.scatter([kx + 0.03], [yk], s=16, facecolor=MUTED, edgecolor=PAPER,
               linewidths=0.7, zorder=6)
    bg.text(kx + 0.10, yk, lab, fontsize=FS_SMALL, color=INK, ha="left",
            va="center")

    def orbit_x(ax):
        ax.set_xlim(*F5.ORBIT_XLIM)
        ax.set_xticks(list(F5.ORBIT_XTICKS))
        return ax

    axk = orbit_x(inset(fig, px, y_ka, pw, D_KA_H))
    axa = orbit_x(inset(fig, px, y_acc, pw, acc_h))
    # Mean over the ten seeds of the search, and 1 s.d. over them.
    rho = np.asarray(relu["rho"])
    for key, _, ls in D_GLOBAL:
        m_, sd_ = np.asarray(relu[key]), np.asarray(relu[key + "_sd"])
        axk.fill_between(rho, m_ - sd_, m_ + sd_, color=rc, alpha=0.22,
                         linewidth=0, zorder=2)
        axk.plot(rho, m_, color=rc, lw=1.1, ls=ls, zorder=3)
        axk.scatter([relu["own_rho"]], [relu["own_" + key]], s=16,
                    facecolor=rc, edgecolor=PAPER, linewidths=0.7, zorder=6)
    # Each line named with its value at the left end: KA and S_10 lie 0.02
    # apart, closer than their dashes can be told at this size, so S_10's
    # name goes under the pair and the other two over their lines.
    xl = rho[0] + 0.03
    for key, lab, va in (("ka", "KA", "bottom"), ("s_k", "$S_{10}$", "top"),
                         ("comm", "$J$", "bottom")):
        v = float(np.mean(relu[key]))
        axk.text(xl, v + (0.04 if va == "bottom" else -0.05),
                 "%s %.2f" % (lab, v), fontsize=FS_SMALL, color=INK,
                 ha="left", va=va)
    for a in order:
        o = d4["orbit"][a]
        rho = np.asarray(o["rho"])
        m_, sd_ = np.asarray(o["acc"]), np.asarray(o["acc_sd"])
        axa.fill_between(rho, m_ - sd_, m_ + sd_, color=ACT_C[a],
                         alpha=0.22, linewidth=0, zorder=2)
        axa.plot(rho, m_, color=ACT_C[a], lw=1.1, zorder=3)
        axa.scatter([o["own_rho"]], [o["own_acc"]], s=16, facecolor=ACT_C[a],
                    edgecolor=PAPER, linewidths=0.7, zorder=6)
    axk.set_ylim(*ALIGN_LIM)
    axk.set_yticks(list(ALIGN_TICKS))
    F5.tidy(axk, ylabel="mode alignment")
    axk.set_xticklabels([])
    axa.set_ylim(*ACC_LIM)
    axa.set_yticks(list(ACC_TICKS))
    F5.tidy(axa, xlabel=r"second-order $\rho$", ylabel="test acc, %")
    # Panel b's two searched networks (seed 4, one of the ten seeds), as
    # open squares at their own readings. Both lie inside the ReLU band.
    # Both labels sit in open space with a leader to their square: the high
    # end is crowded by both nonlinear curves, the low end by the ReLU band, so it goes above it.
    for key, lab, xytext in (("max", r"$\rho$ max", (0.62, 60.0)),
                             ("min", r"$\rho$ min", (-0.55, 81.0))):
        r = d["readings"][key]
        axa.scatter([r["rho"]], [r["test_acc"]], s=18, marker="s",
                    facecolor=PAPER, edgecolor=ACT_C["relu"], linewidths=0.9,
                    zorder=7, clip_on=False)
        axa.annotate(lab, xy=(r["rho"], r["test_acc"]), xytext=xytext,
                     fontsize=FS_SMALL, color=ACT_C["relu"], ha="center",
                     va="center",
                     arrowprops=dict(arrowstyle="-", color=ACT_C["relu"],
                                     lw=0.5, shrinkA=1, shrinkB=3))


def build():
    use_paper_style()
    d = json.load(open(DATA))
    d4 = json.load(open(ORBIT))
    fig, bg = canvas(FIG_W, FIG_H)
    panel_a(fig, bg, R_A, d)
    panel_b(fig, bg, R_B, d)
    panel_c(fig, bg, R_C, d)
    panel_d(fig, bg, R_D, d4, d)
    problems = validate(fig, bg)
    F2.save(fig, OUT, STEM)
    print(f"wrote {OUT}/{STEM}.{{pdf,svg,png}}  "
          f"({FIG_W * 25.4:.0f} x {FIG_H * 25.4:.0f} mm)")
    print("\n".join(["OUTSIDE ITS PANEL:"] + problems) if problems
          else "layout ok: every label inside its panel")


if __name__ == "__main__":
    build()
