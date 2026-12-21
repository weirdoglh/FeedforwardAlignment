"""Figure 5c -- a channel is a neuron: the reading in ImageNet ResNet-50.

The same measurement in a deep convolutional network, where the unit is a
channel and its two vectors are its incoming kernel row and its outgoing
kernel column. All 32 hidden channel populations of the 16 bottleneck blocks,
trained and untrained, and the centre-tap control that keeps only the middle
pixel of each 3x3 kernel.

Reads, and recomputes nothing::

    processed/fig5/resnet50_cosine.json    the cosine run, for its summary
    processed/fig5/resnet50_quadratic.json the quadratic form + its null

``simulations/conv/resnet50_cosine.py`` stores r_q per population but only one
z, and that z is built on the *cosine* Gram; the figure reports the quadratic
form throughout, so its significance comes from the null of the same
statistic in ``simulations/conv/resnet50_quadratic.py``: a two-sided Mantel
permutation test per population (9,999 relabellings), Holm-corrected over the
32 populations of each variant. A population counts as aligned when its
corrected p is under 0.01 and its r_q is positive.

    python code/fig5/prepare_c.py

Writes ``processed/fig5/fig5c.json``.
"""

from __future__ import annotations

import json
import os

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
REPORTS = os.path.join(_ROOT, "processed")
OUT = os.path.join(REPORTS, "fig5", "fig5c.json")
#: A population is aligned at a Holm-corrected p under this. The smallest
#: attainable, 32 / 10,000 = 0.0032, clears it.
ALPHA = 0.01


def load(name):
    with open(os.path.join(REPORTS, "fig5", name + ".json")) as fh:
        return json.load(fh)


def main():
    conv = load("resnet50_cosine")
    convq = load("resnet50_quadratic")
    out = {
        "n_populations": convq["n_populations"],
        "summary": conv["summary"],
        "populations": {
            state: [{"stage": p["stage"], "channels": p["channels"],
                     "r": p["r_q"], "p": p["p_q"], "p_raw": p["p_q_raw"],
                     "name": p["name"]}
                    for p in convq[state]]
            for state in ("trained", "untrained", "centre_tap")},
    }
    #: Counted here from the Holm-corrected p, at ``ALPHA``, so the panel does
    #: not depend on the level the summary's own counts were made at.
    out["alpha"] = ALPHA
    for state in ("trained", "untrained", "centre_tap", "centre_tap_untrained"):
        rows = convq[state]
        out[f"n_sig_{state}"] = int(sum(x["p_q"] < ALPHA and x["r_q"] > 0
                                        for x in rows))
        out[f"n_sig_neg_{state}"] = int(sum(x["p_q"] < ALPHA
                                            and x["r_q"] < 0 for x in rows))
    out["test"] = convq["test"]
    out["n_null"] = convq["n_null"]
    out["r_pooled"] = {st: conv["summary"][st]["r_q"]
                       for st in ("trained", "untrained",
                                  "centre_tap", "centre_tap_untrained")}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    #: Namespaced under ``conv`` like every other fig5*.json key, so the
    #: figure's merged dict says which panel a key belongs to.
    json.dump({"conv": out}, open(OUT, "w"), indent=1)
    print(f"ResNet-50 (quadratic): {out['n_sig_trained']}/{out['n_populations']} "
          f"channel populations aligned (Mantel, Holm p < {ALPHA}) trained, {out['n_sig_untrained']} "
          f"untrained, {out['n_sig_centre_tap']} centre-tap;  pooled r_q "
          f"{out['r_pooled']['trained']:+.3f} against "
          f"{out['r_pooled']['untrained']:+.4f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
