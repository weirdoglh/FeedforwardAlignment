"""Figure 7b and c's data -- the second order of Figure 7a, observed and
rewired, pair by pair.

    python code/fig7/rewired.py          # ~30 min

For every connectome of Figure 7, ``null_spread``'s sample 0
(``code/simulations/connectome/null_spread.py``) rebuilt exactly: the same
cells -- ``default_rng(0).choice`` of every neuron, or all of them for
the worm and MICrONS -- and the same rewired graph (``null_spread.rewire``,
the degree-preserving rewiring of the edges touching those cells), drawn from
``default_rng(1_000_000)`` after the two shuffled baselines ``null_spread``
draws first, so the random stream is consumed in the same order and the
rewiring is the same graph. Both second-order readings are checked against
``null_spread``'s own sample 0. Figure 7 draws FlyWire's
(``fig7/prepare.py``).

For the observed and the rewired adjacency Grams, on all pairs: Pearson on
log(1 + entry), Pearson on the raw entries, the fraction of zero entries; and
every pair sharing at least one partner on each side, for the scatters.

Writes ``processed/fig7/rewired.json`` and ``rewired.npz``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np
from scipy.stats import pearsonr

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]
from lib import connectome as C                                   # noqa: E402

#: ``null_spread``'s own functions, so the rewiring cannot drift from the one
#: Figure 7a is read against.
_spec = importlib.util.spec_from_file_location(
    "null_spread", os.path.join(_ROOT, "code", "simulations", "connectome",
                                "null_spread.py"))
NS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NS)

OUT = os.path.join(_ROOT, "processed", "fig7")
NS_OUT = os.path.join(_ROOT, "processed", "fig7", "null_spread.json")
JOBS = (("celegans", lambda: C.load_celegans()),
        ("celegans_male", lambda: C.load_celegans("male")),
        ("flywire", lambda: C.load_flywire(C.FLY)),
        ("malecns", lambda: C.load_malecns(C.MALECNS)),
        ("microns", lambda: C.load_microns(C.MICRONS)))


def sharing(x, y):
    """Whether pairs share: the pairs sharing an input and an output, an
    input only, an output only and neither, and the phi correlation of the
    two yes-or-no's."""
    i, o = x > 0, y > 0
    n11, n10, n01 = int((i & o).sum()), int((i & ~o).sum()), int((~i & o).sum())
    n00 = len(x) - n11 - n10 - n01
    den = float(n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
    return {"both": n11, "input_only": n10, "output_only": n01,
            "neither": n00,
            "phi": float((n11 * n00 - n10 * n01) / np.sqrt(den))
            if den > 0 else float("nan")}


def readings(x, y):
    return {"r_log": float(pearsonr(np.log1p(x), np.log1p(y)).statistic),
            "share": sharing(x, y),
            "r": float(pearsonr(x, y).statistic),
            "frac_zero_in": float(np.mean(x == 0)),
            "frac_zero_out": float(np.mean(y == 0)),
            "frac_both": float(np.mean((x > 0) & (y > 0))),
            "max": float(max(x.max(), y.max()))}


def sample0(pre, post, n, name, allow):
    """``null_spread``'s sample 0: its cells and its rewired graph."""
    cand = NS.population(name, n, allow)
    N = min(NS.SEL, len(cand))
    sel = (cand if N == len(cand) else
           np.sort(np.random.default_rng(0).choice(cand, N, replace=False)))
    k = len(sel)
    rng = np.random.default_rng(1_000_000)
    #: The two shuffled baselines are drawn first in ``null_spread``; drawing
    #: them here too leaves ``rng`` where the rewiring found it.
    bi, _ = NS.block(pre, post, n, sel)
    NS.shuffled_block(len(bi), k, rng)
    inside = np.zeros(n, bool)
    inside[sel] = True
    m_touch = int(((inside[pre] | inside[post]) & (pre != post)).sum())
    NS.shuffled_degrees(m_touch, k, n, rng)
    st = C.null_strata(pre, post, name)
    p2, q2 = NS.rewire(pre, post, n, sel, rng,
                       None if st is None else st.astype(np.int64))
    return sel, p2, q2


def main():
    os.makedirs(OUT, exist_ok=True)
    ns = json.load(open(NS_OUT))
    res, arrays = {}, {}
    for key, load in JOBS:
        pre, post, wt, n, name, allow = load()
        sel, p2, q2 = sample0(pre, post, n, name, allow)
        N = len(sel)
        iu = np.triu_indices(N, 1)
        r = {"name": name, "n": int(N), "n_pairs": int(len(iu[0]))}
        for tag, (p, q) in (("obs", (pre, post)), ("rew", (p2, q2))):
            Gi, Go = C.grams(p, q, np.ones(len(p)), n, sel)
            x, y = Gi[iu], Go[iu]
            del Gi, Go
            r[tag] = readings(x, y)
            #: Every pair sharing an input, which holds every pair the scatter
            #: draws: those sharing an output too.
            share = x > 0
            arrays[f"{key}_{tag}_x"] = x[share].astype(np.int32)
            arrays[f"{key}_{tag}_y"] = y[share].astype(np.int32)
        #: The check: these are the cells and the rewiring Figure 7a reads.
        t = ns[key]["second_order"]
        r["ns_obs_s0"], r["ns_rew_s0"] = t["observed"][0], t["baseline"][0]
        res[key] = r
        print(key, "obs %.4f (null_spread %.4f)  rew %.4f (null_spread %.4f)  "
              "raw %.3f / %.3f"
              % (r["obs"]["r_log"], r["ns_obs_s0"], r["rew"]["r_log"],
                 r["ns_rew_s0"], r["obs"]["r"], r["rew"]["r"]), flush=True)
        #: The share does not always truncate a file it rewrites.
        for f in ("rewired.json", "rewired.npz"):
            if os.path.exists(os.path.join(OUT, f)):
                os.remove(os.path.join(OUT, f))
        json.dump(res, open(os.path.join(OUT, "rewired.json"), "w"), indent=1)
        np.savez_compressed(os.path.join(OUT, "rewired.npz"), **arrays)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
