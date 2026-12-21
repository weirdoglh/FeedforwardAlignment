"""Figure 6: aligned, permuted, and permuted activity-matched networks across
depth (``deep.py``), 2-5 hidden layers, ten seeds, pretrained on MNIST.

    python code/fig6/figure.py

The three inits (``deep.py``'s arms): aligned (``aligned``); permuted, the
aligned network with every hidden layer's rows permuted (``scrambled``); and
permuted, activity-matched, the permuted network with layer k times g_k so
that every layer's RMS output equals the aligned network's at init
(``matched``).

Top row, the inits themselves (5 hidden layers, ``prepare.py``'s
``processed/fig6/init.json``):

  a  |G_out| and, for each init, |G_in| of eight neurons of hidden layer 5,
     seed 0, off-diagonal only (grey, the diagonal), white at 0; G_out is shown once (aligned
     and permuted share it; matched has it times g_6^2); the three G_in on one
     colour scale, so matched shows permuted's pattern at g_5^2 = 1.9 times
     its level; arrows from each matrix to the next: proportional (G_out to
     aligned G_in), shuffle dendrites (aligned to permuted), scale up
     (permuted to matched)
  b  second-order rho (left) and first-order r (right) at init against
     hidden layer, on one axis
  c  RMS activity at init against layer (hidden 1-5, then the logits), on
     the first 2000 MNIST training images
b-c: seed means, light dots the seeds, the arms side by side.

then the runs:

  d  accuracy against step, one plot per depth; seed means, light lines the
     seeds; the legend in the first plot
  e  training steps to 90% test accuracy against depth, log scale
  f  final test accuracy against depth
  g  USPS test accuracy of the pretrained network as it is, MNIST readout
     included, with no training on USPS, against depth
  h  FashionMNIST linear probe against depth: the network frozen, only a new
     output layer (64 -> 10, softmax cross-entropy) trained on FashionMNIST
e-h: seed means +- s.e.m., the arms side by side in panel a's order
(aligned, permuted, matched), light dots the seeds; at five hidden layers,
brackets mark aligned against permuted and against matched (``tests``).
The figure calls the third arm "matched" throughout.

The reads by depth are tested at five hidden layers only, against the
aligned network, paired by seed (the three arms share the seed's default
draw and data order): two-sided exact Wilcoxon signed-rank, aligned against
permuted and aligned against matched, Holm over the two in a panel; steps on
log10. Each comparison is a bracket over its two arms, labelled ** (Holm p <
0.01) or n.s.; with ten seeds the smallest Holm p is 2 x 2/1024 = 0.0039.
The p-values go to ``processed/fig6/tests.json``.

Reads ``processed/fig6/runs/L<depth>/<arm>-s<seed>.json`` and
``processed/fig6/init.json``.
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib as mpl
import numpy as np
from scipy.stats import wilcoxon

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from fig2 import figure as F                                     # noqa: E402
from fig6 import deep as D                                 # noqa: E402
from fig6 import prepare as P                              # noqa: E402
from fig6 import protocol as S                             # noqa: E402
from style import (ACC_LIM, ACCENT, ALIGN_TICKS, CMAP_IN,        # noqa: E402
                   CMAP_OUT, EMPTY, FS_SMALL, FS_TINY, IN_C,
                   INK, MUTED, OUT_C, bare, canvas, grid_lines,
                   inset, panel, tidy, use_paper_style, validate)

FIGS = os.path.join(_ROOT, "figures")
#: arm: (colour, line style, marker, label)
ARMS = {"aligned": (INK, "-", "o", "aligned"),
        "scrambled": (IN_C, "-", "o", "permuted"),
        "matched": (ACCENT, "-", "o", "permuted, activity-matched")}
#: The per-seed panels: each arm a little to the side of its depth, so the
#: seed dots do not overlap, in panel a's order (aligned, permuted, matched).
DX = {"aligned": -0.22, "scrambled": 0.0, "matched": 0.22}
#: How far toward white a seed's line or dot is drawn, its arm's colour lightened.
LIGHT = 0.5


def light(c):
    r = np.asarray(mpl.colors.to_rgb(c))
    return tuple(r + LIGHT * (1 - r))


#: The steps panel's threshold: 90% test accuracy.
THRESH = 90.0
#: The depths drawn.
DEPTHS = (2, 3, 4, 5)
#: The transfer panels: (record key, title). USPS is read with no training on it
#: (``deep.py``'s zero-shot read); FashionMNIST by the linear probe.
TRANSFER = (("zs_usps", "USPS, no training"),
            ("probe_fashion", "FashionMNIST probe"))
FIG_W = 180.0 * F.MM
#: Row heights: the init row, the accuracy curves, the reads by depth.
INIT_H, CURVE_H, READ_H = 38.0 * F.MM, 40.0 * F.MM, 42.0 * F.MM
COL_W = FIG_W / len(DEPTHS)
#: The init row: its depth, and the neurons of the schematic's Grams.
INIT_L, GRAM_N = P.INIT_L, P.GRAM_N


def seeds():
    """The seeds run for every depth and arm."""
    return tuple(s for s in D.ALL_SEEDS
                 if all(os.path.exists(D.run_path(L, a, s))
                        for L in DEPTHS for a in ARMS))


SEEDS = D.ALL_SEEDS


def load():
    global SEEDS
    SEEDS = seeds()
    recs = {}
    for L in DEPTHS:
        for arm in ARMS:
            for s in SEEDS:
                with open(D.run_path(L, arm, s)) as f:
                    r = json.load(f)
                recs[(L, arm, s)] = r["train"] | {
                    "hidden": r["hidden"], "zs_usps": r["zeroshot"]["usps"],
                    **{f"probe_{t}": r["further"][t]["probe"] for t in S.TARGETS}}
    return recs


def steps_to(tr, key, th):
    """First step at which ``key`` reaches ``th``, linear in log step between
    the two reads that bracket it."""
    s, a = np.asarray(tr["step"], float), np.asarray(tr[key])
    i = int(np.argmax(a >= th))
    if a[i] < th:
        return np.nan
    if i == 0:
        return s[0]
    lo = np.log(max(s[i - 1], 1))
    f = (th - a[i - 1]) / (a[i] - a[i - 1])
    return float(np.exp(lo + f * (np.log(s[i]) - lo)))


def _curves(ax, recs, L, key):
    for arm, (c, ls, _, name) in ARMS.items():
        trs = [recs[(L, arm, s)] for s in SEEDS]
        step = np.asarray(trs[0]["step"], float)
        ok = step > 0
        ys = [np.asarray(tr[key]) for tr in trs]
        for y in ys:
            ax.plot(step[ok], y[ok], color=light(c), lw=0.45, zorder=1)
    for arm, (c, ls, _, name) in ARMS.items():
        trs = [recs[(L, arm, s)] for s in SEEDS]
        step = np.asarray(trs[0]["step"], float)
        ok = step > 0
        ys = [np.asarray(tr[key]) for tr in trs]
        ax.plot(step[ok], np.mean(ys, 0)[ok], color=c, ls=ls, lw=0.8, label=name,
                zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(20, 6e5)
    ax.set_xticks([1e2, 1e3, 1e4, 1e5])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())


def _by_depth(ax, recs, fn, log=False):
    n = len(SEEDS)
    means = {}
    for arm, (c, ls, mk, name) in ARMS.items():
        vals = np.array([[fn(recs[(L, arm, s)]) for s in SEEDS] for L in DEPTHS])
        if log:
            vals = np.log10(vals)
        for L, v in zip(DEPTHS, vals):
            ax.plot(np.full(n, L + DX[arm]), v, "o", ms=1.8, color=light(c), mec="none",
                    zorder=1)
        means[arm] = (vals.mean(1), vals.std(1, ddof=1) / np.sqrt(n))
    for arm in DX:
        c, ls, mk, name = ARMS[arm]
        m, se = means[arm]
        ax.errorbar(np.array(DEPTHS) + DX[arm], m, yerr=se, fmt=mk, ms=2.8, color=c,
                    mec=c, elinewidth=0.8, capsize=0, ls=ls, lw=0.9, label=name, zorder=3)
    ax.set_xticks(DEPTHS)
    ax.set_xlim(DEPTHS[0] - 0.5, DEPTHS[-1] + 0.5)
    if log:
        lo, hi = ax.get_ylim()
        ms = (1, 2, 3, 5) if hi - lo < 1 else (1, 2, 5)   # 3s only on a short axis
        nice = [np.log10(m * 10.0 ** e) for e in range(1, 8) for m in ms]
        ax.yaxis.set_major_locator(mpl.ticker.FixedLocator([v for v in nice if lo <= v <= hi]))
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(
            lambda v, _: f"{10 ** v / 1e3:g}k" if 10 ** v >= 1e3 else f"{10 ** v:g}"))


#: The tests: each other arm against this one, at this depth.
REF, TEST_L = "aligned", 5
TESTS = os.path.join(_ROOT, "processed", "fig6")


def holm(p):
    """Holm-adjusted p-values, in the input's order."""
    p = np.asarray(p, float)
    out, run = np.empty_like(p), 0.0
    for i, k in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        out[k] = run
    return out


def mark(p):
    #: One level, Holm p < 0.01 over the panel's two comparisons, marked **.
    #: The smallest Holm p of the exact test on ten pairs is 2 x 2/1024 = 0.0039.
    return "**" if p < 0.01 else "n.s."


def tests(recs, fn, log):
    """Each other arm against ``REF`` at ``TEST_L`` hidden layers, paired by
    seed: the two-sided Wilcoxon signed-rank p, Holm over the panel's two,
    the mean difference (ref minus arm; log10 for steps) and the seeds where
    ref is higher."""
    rows = []
    a = np.array([fn(recs[(TEST_L, REF, s)]) for s in SEEDS])
    for arm in ARMS:
        if arm == REF:
            continue
        b = np.array([fn(recs[(TEST_L, arm, s)]) for s in SEEDS])
        a_, b_ = (np.log10(a), np.log10(b)) if log else (a, b)
        d = a_ - b_
        rows.append({"depth": TEST_L, "ref": REF, "arm": arm,
                     "diff": float(d.mean()), "ref_higher": int((d > 0).sum()),
                     "n": len(d), "p": float(wilcoxon(a_, b_).pvalue)})
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = float(ph)
    return rows


def _brackets(ax, rows):
    """One bracket per comparison over its two arms' columns at ``TEST_L``,
    the nearer pair lower, each labelled with its mark; the axis adds the
    room above the data."""
    lo, hi = ax.get_ylim()
    span = hi - lo
    rows = sorted(rows, key=lambda r: abs(DX[r["arm"]] - DX[r["ref"]]))
    step, tick = 0.15 * span, 0.03 * span
    ax.set_ylim(lo, hi + (len(rows) + 0.15) * step)
    for i, r in enumerate(rows):
        x0, x1 = sorted((TEST_L + DX[r["ref"]], TEST_L + DX[r["arm"]]))
        y = hi + 0.03 * span + i * step
        ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick], color=INK, lw=0.6,
                zorder=4, clip_on=False, solid_capstyle="butt")
        ns = r["p_holm"] >= 0.05
        ax.text((x0 + x1) / 2, y + (0.012 if ns else -0.012) * span, mark(r["p_holm"]),
                fontsize=FS_TINY if ns else FS_SMALL, color=INK, ha="center",
                va="bottom", zorder=4)


def _col(j):
    """Column j's plot area, left and width, inside a row panel."""
    return j * COL_W + F.MM * 2 + 0.30, COL_W - F.MM * 4 - 0.34


# ------------------------------------------------------------ the init row
def init_stats():
    """``prepare.py``'s inits: per arm, r and rho per hidden layer and RMS
    output per layer (seeds x layers), and seed 0's Grams with the diagonal
    blanked."""
    with open(P.OUT) as fh:
        d = json.load(fh)["arms"]
    eye = np.eye(GRAM_N, dtype=bool)
    return {arm: {"r": np.array(v["r"]), "rho": np.array(v["rho"]),
                  "rms": np.array(v["rms"]),
                  "grams": [np.where(eye, np.nan, np.array(g)) for g in v["grams"]]}
            for arm, v in d.items()}


#: Panel a's name for each init.
SHORT = {"aligned": "aligned", "scrambled": "permuted", "matched": "matched"}
#: Row 1's split: panel a's share of the width; b, c and d share the rest.
A_FRAC = 0.42


def _cbar(fig, x, y, w, lo, hi, cmap):
    ax = inset(fig, x, y, w, 0.05)
    ax.imshow(np.linspace(lo, hi, 256)[None], cmap=cmap, aspect="auto",
              extent=(lo, hi, 0, 1))
    ax.set_yticks([])
    step = 0.01 * np.ceil(max(-lo, hi) / 0.02)    # round ticks, inside the bar
    ax.set_xticks([t for t in (-step, 0, step) if lo <= t <= hi])
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(labelsize=FS_TINY, pad=1.0, length=1.5, colors=INK)


def _per_layer(ax, st, key, layers):
    for arm in DX:
        c = ARMS[arm][0]
        v = st[arm][key]
        xs = layers + DX[arm]
        for row in v:
            ax.plot(xs, row, "o", ms=1.6, color=light(c), mec="none", zorder=1)
        ax.plot(xs, v.mean(0), "-o", ms=2.6, lw=0.8, color=c, mec=c, zorder=3)
    ax.set_xticks(layers)


def _init_row(fig, bg, y0, letters):
    st = init_stats()
    wa = A_FRAC * FIG_W
    wo = (FIG_W - wa) / 3
    # a: G_out once (the same in the three, up to a scale in matched), then
    # each init's G_in, the three on one colour scale.
    x, y, w, h = panel(bg, 0.0, y0, wa, INIT_H, letter=next(letters))
    gap, sep = 0.07, 0.26
    side = (w - 0.04 - sep - 3 * gap) / 4
    top_h, bot_h = 0.44, 0.24
    y_m = y + (h - top_h - side - bot_h) / 2 + bot_h
    xs = [x + 0.02] + [x + 0.02 + side + sep + j * (side + gap) for j in range(3)]
    # Magnitudes, white at 0: a gain then darkens the whole matrix, where on a
    # signed min-to-max ramp it would lighten the negative entries as much as
    # it darkens the positive ones.
    gin = [np.abs(st[arm]["grams"][0]) for arm in ARMS]
    lo, hi = 0.0, np.nanmax(gin)
    go = np.abs(st["aligned"]["grams"][1])
    cells = [(go, CMAP_OUT, 0.0, np.nanmax(go), r"$|G_{out}|$", OUT_C)]
    cells += [(g, CMAP_IN, lo, hi, SHORT[arm], ARMS[arm][0]) for g, arm in zip(gin, ARMS)]
    for cx, (g, cmap, vlo, vhi, title, c) in zip(xs, cells):
        ax = inset(fig, cx, y_m, side, side)
        ax.imshow(g, cmap=cmap.with_extremes(bad=EMPTY), vmin=vlo, vmax=vhi,
                  interpolation="nearest")
        grid_lines(ax, GRAM_N, lw=0.35)
        bare(ax)
        bg.text(cx + side / 2, y_m + side + 0.03, title, fontsize=FS_SMALL + 0.4,
                ha="center", va="bottom", color=c)
    bg.text(xs[1] - 0.04, y_m + side / 2, r"$|G_{in}|$", fontsize=FS_SMALL + 0.4,
            ha="right", va="center", color=IN_C)
    # How each matrix is made from the one before it.
    ya = y_m + side + 0.17
    steps = (("proportional", INK), ("shuffle\ndendrites", IN_C), ("scale up", ACCENT))
    for j, (lab, c) in enumerate(steps):
        x0, x1 = xs[j] + side / 2, xs[j + 1] + side / 2
        bg.add_patch(mpl.patches.FancyArrowPatch(
            (x0 + 0.04, ya), (x1 - 0.04, ya), arrowstyle="-|>", mutation_scale=6,
            connectionstyle="arc3,rad=-0.25", color=c, lw=0.8))
        bg.text((x0 + x1) / 2, ya + 0.25 * (x1 - x0) / 2 + 0.03, lab, fontsize=FS_SMALL,
                ha="center", va="bottom", color=c, linespacing=1.0)
    _cbar(fig, xs[0], y_m - 0.10, side, 0.0, np.nanmax(go), CMAP_OUT)
    _cbar(fig, xs[1], y_m - 0.10, xs[3] + side - xs[1], lo, hi, CMAP_IN)

    # b: rho, then r, per hidden layer, on one axis; one letter.
    layers = np.arange(1, INIT_L + 1)
    x, y, w, h = panel(bg, wa, y0, 2 * wo, INIT_H, letter=next(letters))
    for j, (key, ylab) in enumerate((("rho", r"$\rho$ at init"), ("r", r"$r$ at init"))):
        ax = inset(fig, x + j * wo + 0.34, y + 0.28, wo - 0.48, h - 0.36)
        _per_layer(ax, st, key, layers)
        ax.axhline(0, color=MUTED, lw=0.4, zorder=0)
        ax.set_xlim(0.5, INIT_L + 0.5)
        ax.set_ylim(-0.3, 1.08)
        ax.set_yticks(ALIGN_TICKS)
        tidy(ax, "hidden layer", ylab)

    # c: RMS activity per layer.
    x, y, w, h = panel(bg, wa + 2 * wo, y0, wo, INIT_H, letter=next(letters))
    ax = inset(fig, x + 0.34, y + 0.28, w - 0.40, h - 0.36)
    layers = np.arange(1, INIT_L + 2)
    _per_layer(ax, st, "rms", layers)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mpl.ticker.FixedLocator([0.01, 0.03, 0.1, 0.3, 1]))
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xticklabels([str(k) for k in layers[:-1]] + ["out"])
    ax.set_xlim(0.5, INIT_L + 1.5)
    tidy(ax, "layer", "RMS activity at init")


def build():
    use_paper_style()
    recs = load()
    rows = (INIT_H, CURVE_H, READ_H)
    fig_h = sum(rows)
    fig, bg = canvas(FIG_W, fig_h)
    letters = iter("abcdefghij")
    tops = fig_h - np.cumsum(rows)                 # each row's bottom edge
    _init_row(fig, bg, tops[0], letters)
    _, ya, _, ha = panel(bg, 0.0, tops[1], FIG_W, CURVE_H, letter=next(letters))
    for j, L in enumerate(DEPTHS):
        x, w = _col(j)
        ax = inset(fig, x, ya + 0.28, w, ha - 0.36)
        _curves(ax, recs, L, "test_acc")
        ax.set_ylim(*ACC_LIM)
        ax.set_yticks([10, 40, 70, 100])
        #: The hidden widths rather than the depth: the reads below (e-h) keep
        #: depth on their x axis, and these titles give its key.
        ax.set_title("–".join(str(w) for w in D.widths(L)),
                     fontsize=FS_SMALL + 0.6, color=INK, pad=4, loc="left")
        tidy(ax, "training step", "test accuracy (%)" if j == 0 else None)
        if j == 0:
            hs, _ = ax.get_legend_handles_labels()
            ax.legend(hs, [SHORT[a] for a in ARMS], fontsize=FS_SMALL - 1.4,
                      frameon=False, loc="lower right", handlelength=1.8,
                      borderaxespad=0.1, labelspacing=0.15)

    def to_thresh(tr):
        v = steps_to(tr, "test_acc", THRESH)
        if not np.isfinite(v):
            raise SystemExit(f"a run never reaches {THRESH:.0f}% test")
        return v
    #: Steps to the threshold, final accuracy, USPS, FashionMNIST, one letter
    #: each, as (read, log axis, y label, title). The first two name their
    #: read on the y axis; the final accuracy is titled by its dataset, beside
    #: the transfer reads' titles.
    specs = [(to_thresh, True, f"steps to {THRESH:.0f}% accuracy", None),
             (lambda tr: tr["test_acc"][-1], False, "final test accuracy (%)",
              "MNIST")]
    specs += [(lambda tr, k=k: tr[k], False, None, title) for k, title in TRANSFER]
    report = {}
    for j, (fn, log, ylab, title) in enumerate(specs):
        _, yc, _, hc = panel(bg, j * COL_W, tops[-1], COL_W, READ_H, letter=next(letters))
        x, w = _col(j)
        ax = inset(fig, x, yc + 0.30, w, hc - 0.38)
        _by_depth(ax, recs, fn, log)
        rows = report[title or ylab] = tests(recs, fn, log)
        _brackets(ax, rows)
        if title:
            ax.set_title(title, fontsize=FS_SMALL + 0.4, color=INK, pad=2, loc="left")
        tidy(ax, "hidden layers", ylab)
    os.makedirs(TESTS, exist_ok=True)
    path = os.path.join(TESTS, "tests.json")
    with open(path + ".tmp", "w") as f:
        json.dump({"test": "two-sided Wilcoxon signed-rank, paired by seed, "
                           f"at {TEST_L} hidden layers, Holm over each panel's two",
                   "ref": REF, "seeds": list(SEEDS), "panels": report}, f, indent=1)
    os.replace(path + ".tmp", path)
    for title, rows in report.items():
        print(f"  {title}")
        for r in rows:
            print(f"    L{r['depth']} {r['arm']:9s} diff {r['diff']:+.3f} "
                  f"({r['ref_higher']}/{r['n']})  p {r['p']:.4f}  "
                  f"Holm {r['p_holm']:.4f}  {mark(r['p_holm'])}")

    problems = validate(fig, bg)
    out = os.path.join(FIGS, "main")
    F.save(fig, out, "Fig6")
    print(f"wrote {out}/Fig6.{{pdf,svg,png}}")
    print("\n".join(["OUTSIDE ITS PANEL:"] + problems) if problems
          else "layout ok: every label inside its panel")


if __name__ == "__main__":
    build()
