"""The male CNS's synapses per (pre, post, neuropil), as FlyWire's export has.

    python code/data_prep/malecns_neuropils.py SYN_PARTNERS

``SYN_PARTNERS`` is ``syn-partners-male-cns-v1.0-minconf-0.5-traced-only
.feather`` (2.97 GB, ``gs://flyem-male-cns/v1.0/connectome-data/
flat-connectome/``): one row per synapse between traced bodies, with the
neuropil of its postsynaptic site (``primary_post``). FlyWire's connection
table is already one row per (pre, post, neuropil); this makes the male
CNS's the same, so ``lib.connectome`` reads the two flies' neuropils one way.
Its pair totals are checked against ``connectome-weights-traced.feather``.

Writes ``data/malecns/connection-neuropils.feather`` (``body_pre``,
``body_post``, ``neuropil``, ``synapses``).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pyarrow.feather as pf

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
sys.path[:0] = [_ROOT]

from lib import connectome as C                                   # noqa: E402

OUT = os.path.join(C.MALECNS, C.MALECNS_NEUROPILS)


def main():
    t = pf.read_table(sys.argv[1], columns=["body_pre", "body_post",
                                             "primary_post"])
    pre = t.column("body_pre").to_numpy().astype(np.uint64)
    post = t.column("body_post").to_numpy().astype(np.uint64)
    roi = t.column("primary_post").combine_chunks()
    names = np.asarray(roi.dictionary.to_pylist(), object)
    code = roi.indices.to_numpy(zero_copy_only=False).astype(np.int64)
    del t, roi
    print(f"{len(pre):,} synapses, {len(names)} neuropils", flush=True)
    ids = np.unique(np.concatenate([pre, post]))
    pi = np.searchsorted(ids, pre).astype(np.int64)
    qi = np.searchsorted(ids, post).astype(np.int64)
    del pre, post
    R = len(names)
    key = (pi * len(ids) + qi) * R + code
    del pi, qi, code
    key, n = np.unique(key, return_counts=True)
    r = key % R
    pair = key // R
    tab = pd.DataFrame({
        "body_pre": ids[pair // len(ids)], "body_post": ids[pair % len(ids)],
        "neuropil": pd.Categorical.from_codes(r, names),
        "synapses": n.astype(np.int32)})
    print(f"{len(tab):,} (pair, neuropil) rows", flush=True)
    w = pd.read_feather(os.path.join(C.MALECNS,
                                     "connectome-weights-traced.feather"),
                        columns=["body_pre", "body_post", "weight"])
    tot = tab.groupby(["body_pre", "body_post"], sort=False)["synapses"].sum()
    ref = w.set_index(["body_pre", "body_post"])["weight"]
    both = tot.reindex(ref.index)
    if len(tot) != len(ref) or not np.array_equal(both.to_numpy(),
                                                  ref.to_numpy()):
        raise SystemExit(f"pair totals differ from the weights table: "
                         f"{len(tot):,} pairs against {len(ref):,}")
    print("pair totals match the weights table", flush=True)
    if os.path.exists(OUT):
        os.remove(OUT)
    tab.to_feather(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
