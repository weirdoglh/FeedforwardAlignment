"""The test of a connectome reading against its baseline (Figure 7a,
Supplementary Figure 6a).

The tests read the correlations as they are. The effect size reported beside
them is Cohen's q, their difference on the Fisher scale.

Read whole -- one observed value against ``n`` baselines drawn from its null
(reciprocity, the first order, and the second order of the worms and
MICrONS) -- the test is the two-sided Monte Carlo permutation test: the share
of draws at least as far from the null's mean as the observed value,

    p = (1 + #{|b_i - mean(b)| >= |obs - mean(b)|}) / (n + 1),

which assumes nothing about the null's shape. Its floor is 1 / (n + 1),
0.005 for 200 draws: the observed value lies beyond every draw.

Sampled -- the flies' second order -- each of 25 DISJOINT samples of 4,000
cells gets its own Monte Carlo test, the same p against 200 rewirings of that
sample (``simulations/connectome/mc_disjoint.py``). The mark is ** when every
sample passes p < 0.01, and "n.s." otherwise (``per_sample_mark``); the count
is Supplementary Table 1's. Its effect size is the mean over the samples of
each sample's q. The samples come from one connectome, so a paired t over
many overlapping samples, each against one rewiring, would measure how many
were drawn; it is still computed (``difference_test``) but no figure marks
it.

No correction for multiple tests: each reading answers its own question.
Each test has one level (``ALPHA``), marked with the usual stars: p < 0.01
(**) for the Monte Carlo test, whose floor on 200 draws is 0.005, and
p < 0.001 (***) for the paired t.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import ttest_rel


#: The level of each test, and its mark.
ALPHA = {"permutation": 0.01, "paired t": 0.001}
MARK = {"permutation": "**", "paired t": "***"}


def mark(p, test):
    """The mark of a test at its level: its stars, or "n.s."."""
    return MARK[test] if p < ALPHA[test] else "n.s."


def difference_test(obs, base, whole):
    """Whether a reading differs from its baseline. Returns ``(stat, p,
    test)``: for a reading read whole, ``stat`` is the observed value's
    distance from the baselines' mean in their sds (descriptive only), ``p``
    the Monte Carlo p and ``test`` "permutation"; sampled, ``stat`` is the
    paired t, ``p`` its two-sided p and ``test`` "paired t"."""
    zo = np.asarray(obs, float)
    zb = np.asarray(base, float)
    if whole:
        c = zb.mean()
        d = abs(zo[0] - c)
        #: The tolerance keeps a draw equal to the observed value counted.
        k = int((np.abs(zb - c) >= d - 1e-12).sum())
        return (float((zo[0] - c) / zb.std(ddof=1)),
                float((1 + k) / (len(zb) + 1)), "permutation")
    res = ttest_rel(zo, zb)
    return float(res.statistic), float(res.pvalue), "paired t"


def per_sample(mc, key):
    """Reading ``key`` (e.g. "any/r2") of one connectome's entry ``mc`` in
    ``mc_disjoint``'s summary: the number of samples, how many pass at
    ``ALPHA["permutation"]``, and q's mean and range, for
    ``per_sample_mark``."""
    t = mc["tests"][key]
    return {"n": len(t["p"]),
            "n_pass": int(sum(p < ALPHA["permutation"] for p in t["p"])),
            "q": float(np.mean(t["q"])),
            "q_min": float(np.min(t["q"])), "q_max": float(np.max(t["q"])),
            "p_max": float(np.max(t["p"]))}


def per_sample_mark(t):
    """** when every sample passes, otherwise "n.s."."""
    return MARK["permutation"] if t["n_pass"] == t["n"] else "n.s."


def paired_test(obs, base, whole, delta=0.1):
    """Two-sided minimum-effect test of |Cohen's q| > ``delta``, q the
    difference of the two correlations on the Fisher scale, and its
    equivalence (TOST) complement. Sampled: Wilcoxon signed-rank on the
    paired q, shifted by ``delta``. Read whole: a z-test against the normal
    the baselines draw. Returns ``(p, p_eq, q)``."""
    from scipy.stats import norm, wilcoxon
    obs, base = np.asarray(obs, float), np.asarray(base, float)
    if whole:
        zb = np.arctanh(base)
        q, s = float(np.arctanh(obs[0]) - zb.mean()), float(zb.std(ddof=1))
        up, lo = norm.sf((q - delta) / s), norm.cdf((q + delta) / s)
        eq = max(norm.sf((q + delta) / s), norm.cdf((q - delta) / s))
        return float(min(1.0, 2 * min(up, lo))), float(eq), q
    d = np.arctanh(obs) - np.arctanh(base)
    up = wilcoxon(d - delta, alternative="greater").pvalue
    lo = wilcoxon(d + delta, alternative="less").pvalue
    eq = max(wilcoxon(d + delta, alternative="greater").pvalue,
             wilcoxon(d - delta, alternative="less").pvalue)
    return float(min(1.0, 2 * min(up, lo))), float(eq), float(d.mean())
