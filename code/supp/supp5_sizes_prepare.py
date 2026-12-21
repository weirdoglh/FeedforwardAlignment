"""Supplementary Figure 5a's data -- FlyWire's readings against the number of
cells sampled.

    python code/supp/supp5_sizes_prepare.py      # ~30 min, resumable

Figure 7a reads FlyWire's whole brain on samples of 4,000 cells. This reads it
again by Figure 7a's own code (``simulations/connectome/null_spread.measure``)
with only the sample size changed, ``SIZE_SAMPLES`` samples at each size in
``SIZES``; the largest is Figure 7a's. Larger samples are left out: each
sample computes four eigendecompositions of its N x N Grams, which at 8,000
costs minutes per sample.

Writes ``processed/supp5/supp5_sizes.json``. A size already in the file
is skipped, so an interrupted run resumes.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                                   # noqa: E402
import json                                                       # noqa: E402
import sys                                                        # noqa: E402

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from lib import connectome as C                                   # noqa: E402

#: ``null_spread`` is imported by name, not from its path: its worker pool
#: spawns, and a spawned worker re-imports the module its functions live in.
sys.path.insert(0, os.path.join(_ROOT, "code", "simulations", "connectome"))
import null_spread as NS                                          # noqa: E402

OUT = os.path.join(_ROOT, "processed", "supp5", "supp5_sizes.json")
SIZES = (125, 250, 500, 1000, 2000, 4000)
SIZE_SAMPLES = 50


def sizes(pre, post, n, out, workers):
    """Every reading of the whole brain against the number of cells sampled,
    by Figure 7a's code with only the sample size changed."""
    res = out.setdefault("sizes", {"n_sample": SIZE_SAMPLES, "rows": {}})
    sel0 = NS.SEL
    try:
        for N in SIZES:
            if str(N) in res["rows"]:
                print(f"size {N}: done already", flush=True)
                continue
            #: ``measure`` reads the sample size from the module; the workers
            #: read it from the state ``measure`` hands them.
            NS.SEL = N
            r = NS.measure(pre, post, n, f"FlyWire v783 (whole brain, {N})",
                           None, SIZE_SAMPLES, workers)
            res["rows"][str(N)] = r
            json.dump(out, open(OUT, "w"), indent=1)
    finally:
        NS.SEL = sel0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    pre, post, _, n, _, _ = C.load_flywire(C.FLY)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    sizes(pre, post, n, out, a.workers)
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
