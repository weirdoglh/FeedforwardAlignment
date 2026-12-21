"""Reading a connectome, and measuring one population of its cells.

Four reconstructions arrive in four formats -- a CSV edge list for
*C. elegans*, Parquet plus a TSV annotation for FlyWire, a neuPrint-style dump
for the male CNS, a filtered edge list and an id array for MICrONS -- and
every loader
here returns the same six-tuple::

    (pre, post, wt, n_nodes, name, allow)

``pre``/``post`` are parallel integer arrays, one entry per directed edge, into
a common ``0 .. n_nodes-1`` index. ``wt`` is the synapse count on that edge.
``allow``, when it is not ``None``, is the subset of cells that may be
*compared*: cells whose reconstruction is trusted. It never cuts edges -- a
compared cell's connection vector always runs to every partner in the graph,
trusted or not. Getting that distinction wrong moves the answer.

Beside the loaders: :func:`matched_strata`, each cell's biological stratum;
:func:`grams`, a population's adjacency Grams; and the one null every
reading is taken against, :func:`block_shuffle`. It deals each block's
targets out again at random among the block's sources, so every node keeps
its in- and out-degree within every block -- with the export strata
(:func:`null_strata`) alone, the degree-preserving rewiring; with the matched
strata crossed in, a node also keeps its number of edges to and from each
stratum. A repair step keeps the graph simple, as the observed one is.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import DATA_ROOT

#: Where each reconstruction lives, relative to ``data/``. Both worms are
#: Cook et al. 2019's SI 5 tables, one per sex (``code/data_prep/celegans_edgelist.py``).
WORM = os.path.join(DATA_ROOT, "celegans", "herm_chemical_edgelist.csv")
WORM_MALE = os.path.join(DATA_ROOT, "celegans", "male_chemical_edgelist.csv")
FLY = os.path.join(DATA_ROOT, "flywire")
MICRONS = os.path.join(DATA_ROOT, "microns")
MALECNS = os.path.join(DATA_ROOT, "malecns")
#: The flies' edges are pairs with at least this many synapses, summed over
#: neuropils -- Lin et al. 2024's threshold for FlyWire, against synapses that
#: were detected automatically and not proofread one by one. Every reading is
#: then on that binary graph. Fly pairs are typically many-synapse, so the cut
#: removes mostly the spurious ones. Not applied to the worm (annotated by
#: hand; its weights are serial sections, not synapses) nor to MICrONS, where
#: a cortical pair is mostly one or two synapses and the cut would remove the
#: wiring itself.
FLY_MIN_SYNAPSES = 5
#: The male CNS's cut, FlyWire's five rescaled to its synapse counts. The male
#: CNS detects about 1.9 times as many synapses per neuron (1,069 against 569
#: among the matched central-brain cells, 32,160 and 32,383; its authors scale
#: male weights by 0.581 to compare them with FlyWire's), so five would keep a
#: denser graph there: 1.87 times FlyWire's density among those cells, against
#: 1.02 times at nine. Over every neuron the mean out-degree is 19.4 in FlyWire
#: at five and 19.1 here at nine.
MALECNS_MIN_SYNAPSES = 9


# ----------------------------------------------------------------- loaders
def load_celegans(sex: str = "herm"):
    """Directed chemical edge list, the whole nervous system of one sex:
    ``"herm"`` or ``"male"``. Muscles and end organs stay in the graph as
    partners; ``null_spread.population`` keeps them from being compared."""
    path, name = {"herm": (WORM, "C. elegans hermaphrodite chemical"),
                  "male": (WORM_MALE, "C. elegans male chemical")}[sex]
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    for col in ("Source", "Target", "Type"):
        df[col] = df[col].astype(str).str.strip()
    chem = df[df["Type"] == "chemical"]
    nodes = sorted(set(chem["Source"]) | set(chem["Target"]))
    ix = {x: i for i, x in enumerate(nodes)}
    NODE_IDS[name] = np.array(nodes, dtype=object)
    return (chem["Source"].map(ix).to_numpy(np.int64),
            chem["Target"].map(ix).to_numpy(np.int64),
            chem["Weight"].to_numpy(np.float64), len(nodes), name, None)


def load_flywire(root: str):
    """FlyWire v783's whole brain from the Zenodo export: root_ids.npy +
    connections.feather.

    852 MB, DOI 10.5281/zenodo.10676866, terms-gated. Lives in ``data/flywire``
    beside the worm; the per-neuropil rows have to be collapsed (below).
    """
    ids = np.load(os.path.join(root, "root_ids.npy"),
                  allow_pickle=True).astype(np.uint64)
    tab = pd.read_feather(os.path.join(root, "connections.feather"))
    cols = {c.lower(): c for c in tab.columns}

    def pick(*names):
        for n in names:
            if n in cols:
                return cols[n]
        raise KeyError(f"none of {names} in {list(tab.columns)}")

    pre_id = tab[pick("pre_root_id", "pre_pt_root_id", "pre")].to_numpy(np.uint64)
    post_id = tab[pick("post_root_id", "post_pt_root_id", "post")].to_numpy(np.uint64)
    w = tab[pick("syn_count", "synapse_count", "count", "weight")].to_numpy(np.float64)

    order = np.argsort(ids)
    sid = ids[order]

    def index_of(x):
        j = np.clip(np.searchsorted(sid, x), 0, len(sid) - 1)
        return np.where(sid[j] == x, order[j], -1), sid[j] == x

    pi, hp = index_of(pre_id)
    qi, hq = index_of(post_id)
    ok = hp & hq
    pi, qi, w = pi[ok].astype(np.int64), qi[ok].astype(np.int64), w[ok]

    # The export carries one row per (pre, post, neuropil), so a pair that
    # spans three neuropils appears three times. Collapse to one row per
    # ordered pair, summing synapses, or bincount would read that pair as
    # three edges and inflate every degree. The worm edge list and the MICrONS
    # export are already one row per pair; this makes the three agree.
    key = pi * len(ids) + qi
    o = np.argsort(key, kind="stable")
    key, pi, qi, w = key[o], pi[o], qi[o], w[o]
    start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    w = np.add.reduceat(w, start)
    pi, qi = pi[start], qi[start]
    #: Thresholded on the pair's summed synapses, after the collapse: a pair
    #: with 3 synapses in each of two neuropils is one 6-synapse edge.
    keep = w >= FLY_MIN_SYNAPSES
    pi, qi, w = pi[keep], qi[keep], w[keep]

    name = "FlyWire v783 (whole brain)"
    NODE_IDS[name] = ids
    return pi, qi, w, len(ids), name, None


def load_malecns(root: str):
    """Male CNS v1.0 (Janelia FlyEM / Google Research), the traced connectome.

    The first complete central nervous system of an adult male *Drosophila*,
    released 3 September 2026: 164,587 traced neurons and 124,025,046 synapses
    over 25,563,197 ordered pairs, brain **and** ventral nerve cord. From
    ``connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather``
    (508 MB, ``gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/``),
    saved as ``connectome-weights-traced.feather``.

    The *traced-only* table is the right one to put beside FlyWire, and the
    reason is not size. FlyWire v783's export is already confined to its
    proofread set, so its edges run neuron-to-neuron; the male CNS's full table
    additionally carries every orphan fragment the segmentation produced. Using
    it would give this arm partners the fly arms do not have. The traced table
    holds no glia and no orphans -- it is this reconstruction's own statement
    of what a neuron is -- and it is already one row per ordered pair, unlike
    FlyWire's per-neuropil rows.

    Neither export is thresholded: both keep single-synapse connections, and
    the two median pair weights are both 2. Both fly loaders keep only the
    pairs with enough synapses: five for FlyWire (``FLY_MIN_SYNAPSES``), nine
    here (``MALECNS_MIN_SYNAPSES``), which gives the two flies the same
    connection density. Every traced neuron is compared, as FlyWire is read
    on every neuron.
    """
    tab = pd.read_feather(os.path.join(root, "connectome-weights-traced.feather"),
                          columns=["body_pre", "body_post", "weight"])
    pre_id = tab["body_pre"].to_numpy(np.uint64)
    post_id = tab["body_post"].to_numpy(np.uint64)
    wt = tab["weight"].to_numpy(np.float64)
    #: The node set is taken BEFORE the threshold, so a body whose every pair
    #: is weak stays a node of the graph, as it does in FlyWire's id file.
    ids = np.unique(np.concatenate([pre_id, post_id]))
    strong = wt >= MALECNS_MIN_SYNAPSES
    pre_id, post_id, wt = pre_id[strong], post_id[strong], wt[strong]
    pi = np.searchsorted(ids, pre_id).astype(np.int64)
    qi = np.searchsorted(ids, post_id).astype(np.int64)
    #: Same assertion the MICrONS loader makes, for the same reason: a table
    #: with a pair on two rows would double that pair in every degree count.
    if len(np.unique(pi * len(ids) + qi)) != len(pi):
        raise SystemExit("male CNS: export is not one row per ordered pair")
    name = "male CNS v1.0 (whole CNS)"
    NODE_IDS[name] = ids
    return pi, qi, wt, len(ids), name, None


#: The harmonised annotation for FlyWire, Schlegel et al. v3.1.0, which
#: carries each neuron's predicted transmitter (:func:`cell_transmitters`).
FLYWIRE_ANN = "annotations_v3.1.0.tsv"


def load_microns(root: str):
    """MICrONS, from a static CAVE materialisation export (v1507).

    Deliberately not a live CAVE query: that needs a token, and the full
    connection table is 3 GB. ``data/microns`` holds the extract
    ``code/data_prep/microns_edges.py`` derives from it:
    ``edges_touching_proofread.csv.gz`` (pre, post, n_syn, sum_size) and
    ``proofread_ids.npy`` -- the cells whose axon *and* dendrite are both
    proofread.

    The id file says which neurons are *compared*. It must not be used to
    filter edges: a proofread cell's connection vector has to reach every
    partner in the volume, including the great majority that are not
    proofread. Cutting to proofread-to-proofread edges would truncate both
    vectors and move the answer.

    The weight is the summed synapse size of the pair, because in cortex
    synapse size, not number, is what tracks EPSP amplitude (Holler et al.
    2021).
    """
    tab = pd.read_csv(os.path.join(root, "edges_touching_proofread.csv.gz"),
                      header=None, names=["pre", "post", "n_syn", "sum_size"])
    pre_id = tab["pre"].to_numpy(np.uint64)
    post_id = tab["post"].to_numpy(np.uint64)
    wt = tab["sum_size"].to_numpy(np.float64)
    ids_u = np.unique(np.concatenate([pre_id, post_id]))
    ix = {v: i for i, v in enumerate(ids_u.tolist())}
    pi = np.fromiter((ix[v] for v in pre_id.tolist()), np.int64, len(pre_id))
    qi = np.fromiter((ix[v] for v in post_id.tolist()), np.int64, len(post_id))
    if len(np.unique(pi.astype(np.int64) * len(ids_u) + qi)) != len(pi):
        raise SystemExit("MICrONS: export is not one row per ordered pair")
    #: The proofread cells are both the cells compared and the export set,
    #: which every edge touches (:func:`null_strata`).
    keep = np.load(os.path.join(root, "proofread_ids.npy")).astype(np.uint64)
    allow = np.array(sorted(ix[v] for v in keep.tolist() if v in ix), np.int64)
    label = "MICrONS v1507 (proofread)"
    EXPORT_SETS[label] = allow.copy()
    NODE_IDS[label] = ids_u
    return pi, qi, wt, len(ids_u), label, allow


# ------------------------------------------------------------- the measures
#: Exports that are not whole graphs. MICrONS ships only the edges touching
#: its proofread cells, so every other node keeps only its edges to those
#: cells and its degree is cut short. A plain degree-preserving rewiring then
#: pours the proofread cells' edges onto the few nodes with large degree --
#: mostly the proofread cells themselves -- and inflates the shared-partner
#: counts of the null. ``load_microns`` registers the export set here, by the
#: graph's label, and :func:`null_strata` turns it into rewiring strata.
EXPORT_SETS: dict = {}


def null_strata(pre, post, name):
    """Per-edge stratum for the rewiring (:func:`block_shuffle`), or ``None``
    for a whole graph.

    The stratum is (source in the export set, target in the export set).
    Rewiring only within a stratum keeps, for every node, its in- and
    out-degree to and from export-set nodes and to and from the rest
    separately, so a truncated node can never inherit a proofread hub's edges.
    """
    members = EXPORT_SETS.get(name)
    if members is None:
        return None
    inside = np.zeros(max(int(pre.max()), int(post.max())) + 1, bool)
    inside[members] = True
    return inside[pre].astype(np.int8) * 2 + inside[post].astype(np.int8)


#: Tries per offending edge in :func:`block_shuffle`'s repair.
REPAIR_TRIES = 1000


def block_shuffle(pre, post, lab, rng, order=None):
    """Each block's targets dealt out again at random among its sources.

    ``lab`` gives each edge its block; ``order`` is ``argsort(lab)``, passed
    when the blocks are reused. Every node keeps its number of out-edges and
    of in-edges in every block. A deal can join a pair twice or a node to
    itself; each such edge then trades its target with a random edge of its
    block, as long as neither new edge is a duplicate or a loop, so the graph
    stays simple and every count exact. Returns the new targets and the
    number of edges the repair could not place.
    """
    if order is None:
        order = np.argsort(lab, kind="stable")
    q = np.empty_like(post)
    q[order] = post[np.lexsort((rng.random(len(post)), lab))]
    p = pre
    N = int(max(p.max(), q.max())) + 1
    key = p.astype(np.int64) * N + q
    srt = np.sort(key)
    dup = np.zeros(len(q), bool)
    o = np.argsort(key, kind="stable")
    dup[o[1:][srt[1:] == srt[:-1]]] = True
    bad = np.flatnonzero(dup | (p == q))
    if len(bad) == 0:
        return q, 0
    #: Each edge's block as a run of ``order``.
    sl = lab[order]
    cut = np.flatnonzero(np.diff(sl)) + 1
    start = np.concatenate([[0], cut])
    size = np.diff(np.concatenate([start, [len(sl)]]))
    run = np.empty(len(q), np.int64)
    run[order] = np.repeat(np.arange(len(start)), size)
    #: Edge counts: the deal's (``srt``) plus the repair's changes.
    delta = {}

    def count(k):
        return (int(np.searchsorted(srt, k, "right")
                    - np.searchsorted(srt, k, "left")) + delta.get(k, 0))

    def move(k, d):
        delta[k] = delta.get(k, 0) + d

    left = 0
    for i in rng.permutation(bad).tolist():
        ki = int(p[i]) * N + int(q[i])
        if p[i] != q[i] and count(ki) == 1:
            continue                  # its twin was moved already
        r = run[i]
        a, s = int(start[r]), int(size[r])
        for _ in range(REPAIR_TRIES):
            j = int(order[a + rng.integers(0, s)])
            if p[j] == p[i] or q[j] == q[i]:
                continue
            k1 = int(p[i]) * N + int(q[j])
            k2 = int(p[j]) * N + int(q[i])
            if p[i] == q[j] or p[j] == q[i] or count(k1) or count(k2):
                continue
            move(ki, -1)
            move(int(p[j]) * N + int(q[j]), -1)
            move(k1, 1)
            move(k2, 1)
            q[i], q[j] = q[j], q[i]
            break
        else:
            left += 1
    return q, left


# ------------------------------------------------------ the axonal shuffle
#: Every loader registers its graph's node ids here, by the graph's label --
#: cell names for the worm, body or root ids otherwise -- so
#: :func:`matched_strata` can annotate the nodes without re-reading the graph.
NODE_IDS: dict = {}

#: The AIBS metamodel's cell types, the one MICrONS table that types every
#: proofread cell (``data/microns``), and the soma-depth bin it is crossed
#: with. 100 um is a cortical layer's order of size; it splits the
#: interneuron types, which span layers, and leaves the excitatory types,
#: which are already one layer each, nearly whole.
MICRONS_TYPES = "aibs_metamodel_celltypes_v661_merged.csv.gz"
MICRONS_DEPTH_UM = 100.0
#: Ito et al. 2014's supercategories of the brain's neuropils: (key, name,
#: neuropils), in FlyWire's names without their side. A neuropil in none of
#: them is left out of :func:`neuropil_names`; FlyWire's ocellar ganglion and
#: unassigned synapses (0.03%) lie in none.
FLY_REGIONS = (("OL", "optic lobe", ("ME", "LO", "LOP", "LA", "AME")),
               ("MB", "mushroom body", ("MB_CA", "MB_PED", "MB_VL", "MB_ML")),
               ("AL", "antennal lobe", ("AL",)),
               ("LH", "lateral horn", ("LH",)),
               ("SNP", "superior", ("SMP", "SLP", "SIP")),
               ("INP", "inferior", ("CRE", "ICL", "SCL", "IB", "ATL")),
               ("CX", "central complex", ("FB", "EB", "PB", "NO")),
               ("LX", "lateral complex", ("LAL", "GA", "BU")),
               ("VLNP", "ventrolateral",
                ("AVLP", "PVLP", "PLP", "WED", "AOTU")),
               ("VMNP", "ventromedial", ("VES", "EPA", "GOR", "SPS", "IPS")),
               ("PENP", "periesophageal",
                ("SAD", "AMMC", "FLA", "CAN", "PRW")),
               ("GNG", "gnathal ganglia", ("GNG",)))
#: The male CNS's nerve cord, grouped as coarsely as the brain (Court et al.
#: 2020's neuropils): the leg neuropils of the three thoracic segments with
#: the mVAC that lies among them, the upper tectulum (neck, wing and haltere
#: neuropils), the intermediate and lower tectulum, the abdominal neuromeres
#: and the ovoid.
MALECNS_VNC_REGIONS = (
    ("LEG", "leg neuropils", ("LegNp(T1)", "LegNp(T2)", "LegNp(T3)",
                              "mVAC(T1)", "mVAC(T2)", "mVAC(T3)")),
    ("UTCT", "upper tectulum", ("NTct(UTct-T1)", "WTct(UTct-T2)",
                                "HTct(UTct-T3)")),
    ("LTCT", "lower tectulum", ("IntTct", "LTct")),
    ("ANM", "abdominal neuromeres", ("ANm",)),
    ("OV", "ovoid", ("Ov",)))
#: The male CNS's names for FlyWire's brain neuropils where they differ: its
#: mushroom body is split by lobe, its asymmetric body (which FlyWire does
#: not annotate) lies in the fan-shaped body, and its optic-lobe synapses
#: outside a named optic neuropil are still the optic lobe's. Its synapses in
#: ``CentralBrain-unspecified``, ``VNC-unspecified`` and the nerves lie in no
#: region.
MALECNS_NEUROPIL_NAMES = {"CA": "MB_CA", "PED": "MB_PED", "aL": "MB_VL",
                          "a'L": "MB_VL", "bL": "MB_ML", "b'L": "MB_ML",
                          "gL": "MB_ML", "AB": "FB", "Optic-unspecified": "ME"}
#: ``code/data_prep/malecns_neuropils.py``'s table: the male
#: CNS's synapses per (pre, post, neuropil), as FlyWire's export has them.
MALECNS_NEUROPILS = "connection-neuropils.feather"
#: Each male CNS body's predicted transmitter
#: (``body-neurotransmitters-male-cns-v1.0.feather``).
MALECNS_TRANSMITTERS = "body-neurotransmitters.feather"


def fly_regions(name):
    """The regions of the fly graph ``name``: Ito et al.'s 12, and for the male
    CNS its nerve cord's five after them."""
    if name.startswith("FlyWire"):
        return FLY_REGIONS
    if name.startswith("male CNS"):
        return FLY_REGIONS + MALECNS_VNC_REGIONS
    raise KeyError(f"no neuropil regions for {name!r}")


_ROWS: dict = {}


def _neuropil_rows(name):
    """Every synapse between the neurons of the fly graph ``name``, as
    (pre node, post node, neuropil, synapses) per pair and neuropil -- every
    pair, not only the thresholded edges. ``neuropil`` indexes
    :func:`neuropil_names` (sides apart), -1 for a neuropil in no region.
    Kept for the next call."""
    if name in _ROWS:
        return _ROWS[name]
    regions = fly_regions(name)
    lut = {np_: r for r, (_, _, nps) in enumerate(regions) for np_ in nps}
    if name.startswith("FlyWire"):
        tab = pd.read_feather(os.path.join(FLY, "connections.feather"),
                              columns=["pre_pt_root_id", "post_pt_root_id",
                                       "neuropil", "syn_count"])
        cols = ("pre_pt_root_id", "post_pt_root_id", "syn_count")
    else:
        tab = pd.read_feather(os.path.join(MALECNS, MALECNS_NEUROPILS))
        cols = ("body_pre", "body_post", "synapses")
        lut.update({k: lut[v] for k, v in MALECNS_NEUROPIL_NAMES.items()})
    cat = tab["neuropil"].astype("category")
    names = pd.Series(cat.cat.categories.astype(str))
    #: A neuropil's name without its side: ``SMP_L`` and ``SMP(L)`` are SMP.
    base = names.str.replace(r"(_[LR]|\([LR]\))$", "", regex=True)
    reg_of = base.map(lut).fillna(-1).to_numpy(np.int64)
    kept = np.flatnonzero(reg_of >= 0)
    npl_of = np.full(len(names), -1, np.int64)
    npl_of[kept] = np.arange(len(kept))
    _NAMES[name] = names.to_numpy(object)[kept]
    code = cat.cat.codes.to_numpy()
    ids = NODE_IDS[name]
    order = np.argsort(ids)
    sid = ids[order]

    def node(x):
        j = np.clip(np.searchsorted(sid, x), 0, len(sid) - 1)
        return np.where(sid[j] == x, order[j], -1)

    p = node(tab[cols[0]].to_numpy(np.uint64))
    q = node(tab[cols[1]].to_numpy(np.uint64))
    w = tab[cols[2]].to_numpy(np.float64)
    ok = (p >= 0) & (q >= 0)
    _ROWS[name] = (p[ok], q[ok], npl_of[code][ok], w[ok])
    return _ROWS[name]


_NAMES: dict = {}


def neuropil_names(name):
    """The neuropils of the fly graph ``name``, sides apart, that lie in a
    region: FlyWire's 77, the male CNS's 105."""
    _neuropil_rows(name)
    return _NAMES[name]


def _majority(name, lab, R, side):
    """Each node's majority label among its synapses -- as source
    (``out``) or as target (``in``) -- and its share of them; -1 and 0 where
    it has none."""
    p, q, _, w = _neuropil_rows(name)
    n = len(NODE_IDS[name])
    ok = lab >= 0
    syn = np.zeros(n * R)
    for node, role in ((p, "out"), (q, "in")):
        if side == role:
            syn += np.bincount(node[ok] * R + lab[ok], weights=w[ok],
                               minlength=n * R)
    syn = syn.reshape(n, R)
    total = syn.sum(1)
    share = np.where(total > 0, syn.max(1) / np.maximum(total, 1), 0.0)
    return np.where(total > 0, syn.argmax(1), -1), share


def cell_neuropils(name, side):
    """Each node's neuropil (:func:`neuropil_names`, sides apart): the one
    holding most of its output synapses (``side="out"``, where its axon
    works) or of its input synapses (``"in"``, where its dendrite works).
    A neuron's two often differ (40% of cells), and each fits it better than
    one neuropil for both: median share 0.82 of outputs and 0.86 of inputs
    in FlyWire, against 0.73 of all synapses. Returns the index per node (-1:
    none) and the share."""
    npl = _neuropil_rows(name)[2]
    return _majority(name, npl, len(neuropil_names(name)), side)


def cell_transmitters(name):
    """Each node's predicted transmitter, ``None`` where it has none: FlyWire's
    ``top_nt`` and the male CNS's ``predicted_nt`` (its ``unclear`` is none),
    each predicted from the images of the neuron's own synapses (Eckstein
    et al. 2024), not from its wiring."""
    ids = NODE_IDS[name]
    if name.startswith("FlyWire"):
        ann = pd.read_csv(os.path.join(FLY, FLYWIRE_ANN), sep="\t",
                          usecols=["root_id", "top_nt"],
                          dtype={"root_id": "Int64"}).dropna(subset=["root_id"])
        lab = pd.Series(ann["top_nt"].astype("string").to_numpy(object),
                        index=ann["root_id"].astype(np.uint64).to_numpy())
    elif name.startswith("male CNS"):
        tab = pd.read_feather(os.path.join(MALECNS, MALECNS_TRANSMITTERS),
                              columns=["body", "predicted_nt"])
        nt = tab["predicted_nt"].astype("string")
        lab = pd.Series(nt.where(nt != "unclear").to_numpy(object),
                        index=tab["body"].to_numpy(np.uint64))
    else:
        raise KeyError(f"no transmitters for {name!r}")
    return _by_id(lab, ids)


def shuffle_within(x, group, rng):
    """``x`` permuted among the entries that share a ``group`` label."""
    idx = np.argsort(group, kind="stable")
    perm = np.lexsort((rng.random(len(x)), group))
    out = np.empty_like(x)
    out[idx] = x[perm]
    return out


#: The worm classes whose members differ by a dorsal / ventral letter as well
#: as a side: IL1DL, IL1L and IL1VL are all IL1.
WORM_DV_CLASSES = {"CEM", "CEP", "IL1", "IL2", "OLQ", "RMD", "RME", "SAA",
                   "SAB", "SIA", "SIB", "SMB", "SMD", "URA", "URY"}


def worm_class(names):
    """White et al. 1986's anatomical class of each cell name: the cells that
    share a morphology and a lineage position, told apart only by where in the
    body's symmetry they sit (AVAL / AVAR, VA01..VA12, IL1DL..IL1VR)."""
    names = list(names)
    have = set(names)
    out = []
    for c in names:
        m = re.fullmatch(r"([A-Z]+)\d\d|(DX|EF)\d", c)
        if m:
            out.append(m.group(1) or m.group(2))
            continue
        # a side letter only when the other side exists: AVL and PVR are
        # whole classes, RIR has no partner.
        if c[-1] in "LR" and (c[:-1] + "LR"["RL".index(c[-1])]) in have:
            c = c[:-1]
        if c[-1] in "DV" and c[:-1] in WORM_DV_CLASSES:
            c = c[:-1]
        out.append(c)
    return np.array(out, object)


def _by_id(lab, ids):
    """``lab`` (a Series keyed on id) over ``ids``; an id annotated twice is
    ambiguous and left without a label."""
    lab = lab[~lab.index.duplicated(keep=False)]
    return lab.reindex(ids).to_numpy(object)


def _worm_strata(sex, names, scheme):
    if scheme != "type":
        raise KeyError(f"no {scheme!r} strata for the worm")
    return worm_class(names)


def _fly_strata(name, scheme="type"):
    if scheme == "transmitter":
        return cell_transmitters(name)
    out_np, _ = cell_neuropils(name, "out")
    place = np.append(neuropil_names(name), None)[out_np]
    if scheme == "neuropil":
        return place
    nt = cell_transmitters(name)
    lab = np.full(len(nt), None, object)
    ok = pd.notna(nt) & pd.notna(place)
    lab[ok] = [f"{a}|{b}" for a, b in zip(nt[ok], place[ok])]
    return lab


def _microns_strata(ids, scheme="type"):
    if scheme != "type":
        raise KeyError(f"no {scheme!r} strata for MICrONS")
    cols = [ln.split(",")[0] for ln in open(os.path.join(
        MICRONS, MICRONS_TYPES.replace(".csv.gz", ".header")))]
    tab = pd.read_csv(os.path.join(MICRONS, MICRONS_TYPES), header=None,
                      names=cols)
    #: pt_position is in 4 x 4 x 40 nm voxels; y runs from the pia down.
    depth = np.floor(tab["pt_position_y"] * 0.004 / MICRONS_DEPTH_UM)
    lab = pd.Series((tab["cell_type"] + "|" + depth.astype(int).astype(str))
                    .to_numpy(object),
                    index=tab["pt_root_id"].to_numpy(np.uint64))
    #: A root holding two nuclei is a merge; it has no one type.
    return _by_id(lab, ids)


def matched_labels(name, scheme="type"):
    """The labels behind :func:`matched_strata`, ``"type|region"`` per node
    (the worm's class alone), ``None`` where a cell has no label.

    ``scheme`` is a way to read a cell's stratum:

        type         what the cell is and where its axon works, never read
                     off the wiring: anatomical class (worm); predicted
                     transmitter x the neuropil holding most of its output
                     synapses (fly); AIBS type x soma depth (mouse).

    and for the flies, Supplementary Figure 6's ladder, place and identity
    apart:

        neuropil     the neuropil holding most of its output synapses.
        transmitter  its predicted transmitter.
    """
    ids = NODE_IDS[name]
    if name.startswith("C. elegans"):
        return _worm_strata("male" if " male " in name else "herm", ids,
                            scheme)
    if name.startswith(("FlyWire", "male CNS")):
        return _fly_strata(name, scheme)
    if name.startswith("MICrONS"):
        return _microns_strata(ids, scheme)
    raise KeyError(f"no matched strata for {name!r}")


def matched_strata(name, scheme="type"):
    """One integer per node of the graph ``name``: its matched stratum, the
    cells an axonal shuffle may move its axon among.

    A stratum is a cell type within a region, so a shuffle inside it keeps
    every difference between types and between regions -- in arbor size, in
    degree, in where the partners lie -- and destroys only which cell of a
    type carries which axon. First-order alignment that survives it is not a
    statement about types or sizes.

    Every label is biological -- morphology, synapse or nucleus
    ultrastructure, where the synapses lie -- and none is read off the
    wiring. The fly ``cell_type`` and ``type`` columns are not used for that
    reason: both were assigned partly by connectivity clustering (CBLAST,
    cross-matching), so matching on them would match on the in- and
    out-degrees under test.

    ``C. elegans``  the anatomical class (``worm_class``) -- the bilateral,
                    radial or serial homologues of one cell.
    flies           the predicted transmitter (:func:`cell_transmitters`) x
                    the neuropil holding most of the cell's output synapses
                    (:func:`cell_neuropils`), where the axon being moved
                    works.
    MICrONS         the AIBS metamodel's type -- classified from perisomatic
                    ultrastructure -- x the soma's 100 um depth bin.

    A cell with no label is its own stratum and keeps its own axon, which
    can only make the shuffle more conservative.

    ``scheme`` picks another reading of a stratum (:func:`matched_labels`);
    Supplementary Figure 6 sets them side by side.
    """
    code, _ = pd.factorize(pd.Series(matched_labels(name, scheme),
                                     dtype="string"))
    miss = code < 0
    code[miss] = code.max() + 1 + np.arange(int(miss.sum()))
    return code.astype(np.int64)


def edge_strata(name, pre, post, scheme="type"):
    """One integer per edge of a fly graph: its block in Supplementary Figure
    7's rewiring, (the source's label, the target's label), so every cell
    keeps its number of edges to and from every label.

    ``neuropil``     the source's output neuropil and the target's input
                     neuropil (:func:`cell_neuropils`): where an edge's axon
                     and dendrite work.
    ``transmitter``  each cell's predicted transmitter
                     (:func:`cell_transmitters`).
    ``type``         the neuropils, each crossed with its cell's transmitter.

    The label is taken at both ends: a block by one end alone structures one
    Gram and not the other, and lowers the second order below the plain
    degree-preserving rewiring (FlyWire sample 0: the source's transmitter
    alone 0.068, against 0.090; both ends 0.102). An edge with an end
    without a label is its own block and keeps its target.
    """
    nt, _ = pd.factorize(pd.Series(cell_transmitters(name), dtype="string"))
    if scheme == "transmitter":
        src = tgt = nt
    else:
        src, tgt = cell_neuropils(name, "out")[0], cell_neuropils(name, "in")[0]
        if scheme == "type":
            K = int(nt.max()) + 1
            src = np.where((src < 0) | (nt < 0), -1, src * K + nt)
            tgt = np.where((tgt < 0) | (nt < 0), -1, tgt * K + nt)
    a, b = src[pre], tgt[post]
    M = int(max(src.max(), tgt.max())) + 1
    lab = np.where((a < 0) | (b < 0), -1, a.astype(np.int64) * M + b)
    out, _ = pd.factorize(lab)
    miss = lab < 0
    out[miss] = out.max() + 1 + np.arange(int(miss.sum()))
    return out.astype(np.int64)


def grams(pre, post, wt, n_nodes, sel):
    """(G_in, G_out) in the quadratic form, over the neurons in ``sel``.

    The matrix is built from the WHOLE graph and then sliced, so a neuron's
    connection vector reaches every partner, not only the selected ones.
    """
    M = sp.csr_matrix((wt, (pre, post)), shape=(n_nodes, n_nodes))
    W_in = M[:, sel].T.tocsr()      # rows: selected neurons, cols: all partners
    W_out = M[sel, :].tocsr()
    # Stay sparse through the product. Densifying W first costs
    # n_nodes x k floats -- 60 GB for MICrONS at k=2088 -- while the result is
    # only k x k. The Gram matrices are small; the operands are not.
    return (np.asarray((W_in @ W_in.T).todense(), np.float64),
            np.asarray((W_out @ W_out.T).todense(), np.float64))


__all__ = ["WORM", "WORM_MALE", "FLY", "MICRONS", "MALECNS", "FLY_MIN_SYNAPSES",
           "MALECNS_MIN_SYNAPSES", "FLYWIRE_ANN",
           "EXPORT_SETS", "load_celegans", "load_flywire",
           "load_malecns", "load_microns", "null_strata",
           "block_shuffle", "shuffle_within", "matched_strata", "grams",
           "FLY_REGIONS", "MALECNS_VNC_REGIONS", "fly_regions",
           "neuropil_names", "cell_neuropils", "cell_transmitters",
           "edge_strata"]
