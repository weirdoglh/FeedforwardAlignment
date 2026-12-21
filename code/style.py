"""Shared look for the manuscript figures.

One place for the palette, the type, and the small drawing primitives so that
every panel of every figure speaks the same visual language. The two colours
that carry the argument are fixed here and used nowhere else for decoration:

    IN_C   the input side of a neuron -- dendrite, u_i, G_in
    OUT_C  the output side           -- axon,     v_i, G_out

Every edge in every diagram is drawn leaving red and arriving blue, so which
end of an edge touches a neuron says which of its two vectors the edge belongs
to. That is the whole visual grammar.

Figures are laid out in *inches* on a background axes whose data limits equal
the figure size, so one data unit is one inch and circles are circles.
"""

from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")

import matplotlib._mathtext as _mathtext
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# --------------------------------------------------------------------- palette
INK = "#14181d"          # body text, node outlines
MUTED = "#6f7a87"        # glosses, axis furniture
HAIRLINE = "#ccd3db"     # panel frames, rules
PAPER = "#ffffff"
IN_C = "#2c6fbb"         # input side: dendrite, u_i, G_in
OUT_C = "#d1495b"        # output side: axon, v_i, G_out
HUB = "#9aa3ad"          # the shared third neuron k
ACCENT = "#d98a2b"       # plasticity, and the open question
SYN_C = "#8a5a2b"        # a single synapse, as distinct from a connection

# --------------------------------------------------------------------- type
#: The panel letter is Arial Bold 8 pt, which is what Nature asks for, and it
#: is named explicitly rather than inherited so that it stays Arial even if a
#: caller changes the body face.
FS_LETTER = 8.0          # panel letter
LETTER_FONT = "Arial"
#: Every other piece of type in a panel. Nature's floor is 5 pt at final size
#: and its ceiling for panel type is around 7 pt, so 7 pt is the largest
#: compliant size and the most legible one: FS_TEXT for labels, keys and
#: annotations, FS_SMALL for tick labels, FS_TINY for node labels.
FS_TEXT = 7.0
FS_TITLE = 7.6           # panel title (drawn only with SHOW_TITLES)
FS_SMALL = 6.0           # glosses, tick labels
FS_TINY = 5.4            # node labels


def sequential(hue):
    """A ``paper -> hue`` ramp, for magnitudes drawn in one side's colour."""
    return mpl.colors.LinearSegmentedColormap.from_list("seq", [PAPER, hue])


#: The Gram matrices' ramps: white to the side's hue, scaled to each matrix's
#: own minimum and maximum. A diverging ramp with a neutral pole would spend
#: half of every panel -- these Grams are 47 to 54% negative off the diagonal
#: -- on a grey common to both sides, so G_in and G_out would read as the same
#: field twice; deep tones of each hue at the poles would put near-black at
#: the diagonal, and a matrix drawn in "blue" should not have black entries.
CMAP_IN = sequential(IN_C)
CMAP_OUT = sequential(OUT_C)

# A grey ramp for weight matrices that keeps empty entries visibly empty
# rather than letting them merge into the white page.
W_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "weights", ["#b7bfc8", "#14181d"])
EMPTY = "#eef1f5"


#: Ratio a subscript is set at, relative to the text around it. matplotlib
#: ships 0.7, which at the 7 pt of :data:`FS_TEXT` puts a subscript at 4.9 pt
#: -- just under Nature's 5 pt floor, and the floor applies to every character
#: including the ij of W_ij. 0.75 lands it at 5.25 pt and still reads as a
#: subscript. There is no rcParam for this, so the module constant is set
#: directly; it is read at render time, so setting it here takes effect.
MATH_SHRINK = 0.75


def use_paper_style() -> None:
    """rcParams for a print figure: Arial, hairline rules, no chartjunk."""
    plt.rcdefaults()
    _mathtext.SHRINK_FACTOR = MATH_SHRINK
    # Arial first: Nature asks for it by name, and on this machine Helvetica is
    # a .ttc collection that some PDF consumers handle worse than Arial's plain
    # TrueType.
    sans = ["Arial", "Helvetica", "Helvetica Neue", "DejaVu Sans"]
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": sans,
        "font.size": FS_TEXT,
        "axes.labelsize": FS_TEXT,
        "axes.titlesize": FS_TEXT,
        "legend.fontsize": FS_TEXT,
        "xtick.labelsize": FS_SMALL,
        "ytick.labelsize": FS_SMALL,
        "text.color": INK,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "savefig.transparent": False,
        "pdf.fonttype": 42,      # embed as TrueType, not Type 3
        "ps.fonttype": 42,
        "svg.fonttype": "none",  # keep text as text in the SVG
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "it",
        # Symbols Arial has no glyph for -- the angle brackets, the large
        # operators -- come from somewhere else, and *which* somewhere matters
        # for the SVG. matplotlib's default fallback is Computer Modern, whose
        # cmex10 is custom-encoded: the left and right angle brackets sit at
        # byte 0xAD and 0xAE. With ``svg.fonttype: none`` the SVG carries the
        # raw code point and the font name, so a viewer without cmex10
        # installed drew a soft hyphen and a *registered-trademark sign* where
        # the brackets of every inner product belonged. STIX is Unicode-encoded
        # TrueType, so the same fallback writes U+27E8 and U+27E9 and the worst
        # a viewer can do is show a box instead of the wrong glyph. The PDF was
        # never affected: it embeds whichever font it used.
        "mathtext.fallback": "stixsans",
    })


# Panel rectangles registered by :func:`panel`, so :func:`validate` can check
# that nothing a script draws has escaped the box it was meant for.
PANELS: list = []


def canvas(width: float, height: float):
    """A figure plus a background axes measured in inches."""
    PANELS.clear()
    fig = plt.figure(figsize=(width, height))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, width)
    bg.set_ylim(0, height)
    bg.set_axis_off()
    bg.patch.set_alpha(0)
    fig._paper_size = (width, height)
    return fig, bg


def text_width(fig, s, fontsize):
    """Width of ``s`` in inches, as it will actually be set.

    Laying a key or a wrapped line out from measured widths rather than from
    hand-picked stops is what keeps it correct when the panel, the type size or
    the wording changes.
    """
    t = fig.text(0, 0, s, fontsize=fontsize)
    wpx = t.get_window_extent(fig.canvas.get_renderer()).width
    t.remove()
    return wpx / fig.dpi


def inset(fig, x, y, w, h):
    """An axes placed by inches on the figure created by :func:`canvas`."""
    W, H = fig._paper_size
    return fig.add_axes([x / W, y / H, w / W, h / H])


def overlay(fig):
    """A second background axes, in the same inches, drawn *above* the insets.

    Artists on the background axes from :func:`canvas` are painted under every
    inset, whatever zorder they are given: an axes is a figure child, and one
    axes cannot interleave with another's contents. So anything that has to
    cross an inset -- a link from a cell of one matrix to a cell of another --
    goes on an overlay created after the insets it spans.
    """
    W, H = fig._paper_size
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_axis_off()
    ax.patch.set_alpha(0)
    # It spans the whole figure by construction, so :func:`validate` must not
    # read it as an axes that has escaped its panel. Only its *contents* are
    # inside a panel, and those are drawn as data, not as a child axes.
    ax._paper_exempt = True
    return ax


# --------------------------------------------------------------------- panels
#: One vertical scale for every plot of an alignment, and one for every plot of
#: an accuracy, wherever they appear in the paper.
#:
#: **Alignment 0 to 1.** A correlation's ceiling is 1, and an axis that stops at
#: the largest value in the data invites the top of the plot to be read as the
#: ceiling: at 0.8 a curve sitting at +0.83 looks saturated when it is at 83% of
#: the way. Fixing the axis also makes the figures comparable to each other.
#:
#: **Accuracy 10 to 100.** Ten per cent is chance for MNIST's ten classes and
#: 100 is perfect, so the axis runs between the two levels that mean something
#: for any of these networks. On it the train and test curves' separation is
#: about one per cent of the height and nearly invisible -- which is the honest
#: picture, and the numbers are in the caption.
ALIGN_LIM, ALIGN_TICKS = (0.0, 1.0), (0.0, 0.5, 1.0)
#: The one exception, for a panel whose measured values are genuinely negative:
#: Figure 5c's untrained control, where 15 of 32 populations read below zero.
#: Same ceiling and same ticks; only the floor drops, so the axis is still
#: comparable with every other alignment axis in the paper.
ALIGN_LIM_NEG = (-0.10, 1.0)
ACC_LIM, ACC_TICKS = (10.0, 100.0), (10, 100)

#: One symbol per order, everywhere. ``r`` is the first-order reading -- a
#: correlation over the 128 neurons, ||u_i|| against ||v_i||. ``rho`` is the
#: second-order one -- a correlation over the 8128 pairs, which is what the
#: paper calls the local alignment. They are different statistics of different
#: length and the figures should not use one symbol for both.
SYM_FIRST, SYM_SECOND = "$r$", r"$\rho$"

#: The boundary left clear inside a panel, in millimetres and then in inches.
#: Content runs to it on every side, so a finished panel is its trim size less
#: a 2 mm frame of white -- the smallest margin a page layout can rely on and
#: still not clip a descender or a hairline.
PAD_MM = 2.0
PAD = PAD_MM / 25.4

#: Height in inches reserved for the panel-letter line. Nothing else is drawn
#: on it, so the letter reads as a label *on* the panel rather than as the
#: first word of the panel's first sentence.
LETTER_LINE = 0.20

#: Whether the in-panel titles are drawn. They are not: a journal panel carries
#: its letter and nothing else, and what the titles said belongs in the caption,
#: where an editor can copy-edit it. The strings are still passed at every call
#: site rather than deleted -- they are the one-line statement of what each
#: panel claims, they are worth keeping next to the code that draws it, and
#: flipping this back to ``True`` restores every one of them.
SHOW_TITLES = False


def panel(bg, x, y, w, h, letter=None, title=None):
    """A panel: a letter alone on its own line, and no frame.

    The panel has no drawn boundary. Panels are separated by white space, which
    is what a journal expects and what lets a panel be lifted into a page
    layout without a box travelling with it. The rectangle is still registered
    in :data:`PANELS`, so :func:`validate` is unaffected -- the frame was
    never what defined the panel, only what drew it.

    Returns the inner rectangle left for content.
    """
    PANELS.append((x, y, w, h, letter))
    top = y + h - PAD
    if letter is not None:
        bg.text(x + PAD, top, letter, fontsize=FS_LETTER, fontweight="bold",
                fontname=LETTER_FONT, ha="left", va="top", color=INK)
        top -= LETTER_LINE
    if title is not None and SHOW_TITLES:
        bg.text(x + PAD, top, title, fontsize=FS_TITLE, fontweight="bold",
                ha="left", va="top", color=INK)
        top -= 0.20
    return x + PAD, y + PAD, w - 2 * PAD, top - (y + PAD)


def tidy(ax, xlabel=None, ylabel=None):
    """Axis furniture, black.

    Grey furniture on a 60 mm panel reads as faded rather than as
    subordinate, so spines and ticks stay ink and only the top and right go.
    """
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=FS_SMALL, pad=1.2, length=2, colors=INK)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS_TEXT, color=INK, labelpad=1.0)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FS_TEXT, color=INK, labelpad=1.5)


# --------------------------------------------------------------------- graphs
def node(ax, x, y, r=0.045, label=None, fill=PAPER, edge=INK,
         label_color=None):
    ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=edge,
                        linewidth=0.9, zorder=5))
    if label:
        ax.text(x, y - 0.004, label, fontsize=FS_TINY, ha="center", va="center",
                color=label_color or (PAPER if fill != PAPER else INK),
                zorder=6, fontstyle="italic")


def grid_lines(ax, n, lw=0.45):
    """White separators between the cells of an imshow'd n x n matrix."""
    for k in range(n + 1):
        ax.axhline(k - 0.5, color=PAPER, lw=lw, zorder=3)
        ax.axvline(k - 0.5, color=PAPER, lw=lw, zorder=3)


def frame(ax, color=INK, lw=0.7):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(color)
        sp.set_linewidth(lw)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def validate(fig, bg):
    """Report any text or axes that has escaped every registered panel.

    A multi-panel schematic is laid out by hand in inches, so an overlong
    caption fails silently: it simply runs past the frame and into the next
    panel. This turns that into a build-time error.
    """
    tol = 0.012
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = bg.transData.inverted()

    items = [(repr(t.get_text()[:44]), t.get_window_extent(rend))
             for t in bg.texts]
    items += [(f"<axes at {ax.get_position().x0:.2f}>", ax.get_tightbbox(rend))
              for ax in fig.axes
              if ax is not bg and not getattr(ax, "_paper_exempt", False)]

    bad = []
    for name, bb in items:
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        if not any(px - tol <= x0 and x1 <= px + pw + tol and
                   py - tol <= y0 and y1 <= py + ph + tol
                   for px, py, pw, ph, _ in PANELS):
            bad.append(f"  {name}  x {x0:.3f}..{x1:.3f}  y {y0:.3f}..{y1:.3f}")
    return bad
