"""Collect what Figure 3 shows into ``processed/fig3/fig3.json``.

Panel b's curves -- alignment, accuracy, norms and the dimension of the
change, each as a mean and 1 s.d. over five seeds -- are read from the
random- and true-label runs' checkpoints. Panel c is extracted from

    processed/fig3/feedback_alignment.json the feedback-alignment and
                                                 three-factor (e-prop) arms

    python code/fig3/prepare.py

What ``r`` and ``r_fb`` mean
---------------------------
For a hidden population, ``r`` is the usual local alignment: the incoming
similarity against the similarity of the *forward* outgoing matrix ``W_post``.
``r_fb`` is the same reading taken against the *backward* matrix instead -- the
one the update rule actually multiplies by. Under backprop those are the same
matrix, so the two readings coincide by construction and the angle between them
is zero. Under feedback alignment the backward matrix is a fixed random ``B``,
and the two come apart: that gap is the mechanism claim, stated as a number.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]
from lib.config import processed_json
from lib.similarity import COMPONENTS, alignment_metrics

ROOT = _ROOT
OUT = os.path.join(ROOT, "processed", "fig3", "fig3.json")
#: ``r_q`` and ``r_q_fb`` are the quadratic readings; ``r`` and ``r_fb`` the
#: cosine ones. The figure draws the quadratic pair, so that every figure
#: reports the same quantity; the cosine pair is kept in the JSON because the
#: two-phase decomposition of panel b is stated against it in the text.
KEYS = ("r", "r_q", "r1", "overlap", "r_fb", "r_q_fb", "angle", "r_out_fb")

#: The seeds every panel-b quantity is averaged over, in one place rather than
#: repeated as a default in each function that reads a run. Five: panel b's
#: subject is *where* the second-order relation turns over, and the peak epoch
#: is an argmax over a curve that is nearly flat at its top, which is the kind
#: of statistic a third seed moves and a fifth does not.
SEEDS = (0, 1, 2, 3, 4)

#: Panel c's arms. ``eprop-deriv`` is the three-factor rule (lib/eprop.py): the
#: output error broadcast to each hidden population through its own fixed
#: random B, gated by phi'(a) times the presynaptic rate. At ``h_2`` its update
#: has the same form as random feedback's, through a different random matrix.
#: Its h_1 angle is NaN: there B is [10, 512] and W_post [128, 512].
FEEDBACK_ARMS = ("relu|backprop", "relu|feedback", "relu|eprop-deriv")


def write_json(out):
    """Write ``fig3.json`` in full."""
    if os.path.exists(OUT):
        os.remove(OUT)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)


def _ext(st, k):
    """Population ``k``'s extended incoming matrix ``[W | b]`` as float64 numpy:
    every reading of the incoming side is taken on it
    (``lib.alignment.extended``)."""
    return np.concatenate([st[f"layers.{k}.weight"].numpy(),
                           st[f"layers.{k}.bias"].numpy()[:, None]],
                          axis=1).astype(np.float64)


def mean_over_seeds(rows, key):
    return float(np.mean([row[key] for row in rows]))


def sd_over_seeds(rows, key):
    """Spread of a final-checkpoint reading across the seeds, as 1 s.d.

    Panel c draws it as an error bar on each reading. The spreads are not
    uniform and the difference matters: under backprop the
    quadratic reading varies by 0.006 across ten seeds, and under random
    feedback the reading against ``G_B`` varies by 0.036 -- six times as much,
    because the fixed random ``B`` is a different matrix in every run.
    """
    return float(np.std([row[key] for row in rows], ddof=1))


def norm_trajectory(tag_fmt, seeds=SEEDS):
    """Mean incoming and outgoing weight norm per epoch, for both hidden layers.

    For hidden population ``k`` the incoming matrix is ``layers.k`` and the
    outgoing one ``layers.k+1``, so ``u`` is the mean row norm of the first and
    ``v`` the mean column norm of the second. Reported relative to
    initialisation: the two runs start from the same distribution, so the
    growth factor is the quantity of interest and can be read off the axis.
    """
    out = {}
    for pop in (0, 1):
        us, vs = [], []
        for seed in seeds:
            path = os.path.join(ROOT, "runs", "mlp", tag_fmt.format(seed),
                                "training.pth")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            u = [float(np.linalg.norm(_ext(st, pop), axis=1).mean())
                 for st in payload["checkpoints"]]
            v = [float(np.linalg.norm(st[f"layers.{pop + 1}.weight"].numpy(),
                                      axis=0).mean())
                 for st in payload["checkpoints"]]
            us.append(np.array(u) / u[0])
            vs.append(np.array(v) / v[0])
        out[str(pop)] = {"u": np.mean(us, axis=0).round(4).tolist(),
                         "v": np.mean(vs, axis=0).round(4).tolist(),
                         "u_sd": curve_sd(us, 4), "v_sd": curve_sd(vs, 4)}
    return out


def curve_sd(rows, digits):
    """1 s.d. across seeds at every point of a curve, for panel b's bands."""
    return np.std(np.asarray(rows, dtype=float), axis=0,
                  ddof=1).round(digits).tolist()


def label_curves(seeds=SEEDS):
    """Panel b's alignment and accuracy curves, every seed, from the runs.

    Read from the checkpoints, every seed; the alignment readings are
    ``lib.similarity.COMPONENTS``. Returns
    ``(epochs, alignment, alignment_sd, accuracy, accuracy_sd)``.
    """
    align, align_sd, acc, acc_sd, epochs = {}, {}, {}, {}, None
    for lab, tag_fmt in LABEL_TAGS:
        rho = {pop: {c: [] for c in COMPONENTS} for pop in ("0", "1")}
        runs_acc = {"train": [], "test": []}
        for seed in seeds:
            path = os.path.join(ROOT, "runs", "mlp",
                                tag_fmt.format(seed), "training.pth")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            assert epochs is None or list(payload["epochs"]) == epochs
            epochs = list(payload["epochs"])
            for pop, comps in rho.items():
                k = int(pop)
                for comp, rows in comps.items():
                    rows.append([alignment_metrics(
                        st[f"layers.{k}.weight"], st[f"layers.{k + 1}.weight"],
                        form=COMPONENTS[comp],
                        b_pre=st[f"layers.{k}.bias"])["pearson"]
                        for st in payload["checkpoints"]])
            for split in runs_acc:
                runs_acc[split].append(list(payload[f"{split}_acc"]))
        align[lab] = {pop: {c: np.mean(v, axis=0).round(5).tolist()
                            for c, v in comps.items()}
                      for pop, comps in rho.items()}
        align_sd[lab] = {pop: curve_sd(comps["combined"], 5)
                         for pop, comps in rho.items()}
        acc[lab] = {sp: np.mean(v, axis=0).round(3).tolist()
                    for sp, v in runs_acc.items()}
        acc_sd[lab] = {sp: curve_sd(v, 3) for sp, v in runs_acc.items()}
    return epochs, align, align_sd, acc, acc_sd


#: The two label conditions of panel b, by the run tags they are trained under.
LABEL_TAGS = (("origin", "512_128-relu-origin-rnd-s{}-e100"),
              ("rndlab", "512_128-relu-rndlab-rnd-s{}-e100"))


def change_dimension(tag_fmt, seeds=SEEDS):
    """Effective dimension of each hidden population's incoming-weight change.

    For hidden population ``k`` the change is ``W_in(t) - W_in(0)``, with
    ``W_in = layers.k``: everything learning has written into the incoming
    weights since initialisation. Its effective dimension is the participation
    ratio of its squared singular values, ``(sum s^2)^2 / sum s^4`` -- 1 when
    the change is a single direction, ``min(shape)`` when it is spread evenly
    over all of them (128 for hidden 2, 512 for hidden 1).

    This is panel b's account of the late phase. Under random labels the
    dimension holds at about 35-40 through the early phase and then doubles
    while the alignment falls: memorising arbitrary labels writes changes
    specific to individual samples into many new directions, and those changes
    are barely aligned (rho 0.20 for the change from the peak to epoch 100,
    against 0.71 for the change up to the peak). True labels stay at 8-14.

    Only the incoming side is measured. Hidden 2's outgoing change is 10 x 128,
    so its dimension cannot exceed 10, and it sits at about 9 throughout under
    both conditions -- a curve that cannot move says nothing.

    Epoch 0 is ``None``: there is no change yet, and the ratio is 0 / 0.
    """
    per = {0: [], 1: []}
    for seed in seeds:
        path = os.path.join(ROOT, "runs", "mlp", tag_fmt.format(seed),
                            "training.pth")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cps = payload["checkpoints"]
        for pop in per:
            W0 = _ext(cps[0], pop)
            row = []
            for st in cps[1:]:
                s = np.linalg.svd(_ext(st, pop) - W0, compute_uv=False) ** 2
                row.append(float(s.sum() ** 2 / (s ** 2).sum()))
            per[pop].append(row)
    return {str(pop): {"mean": [None] + np.mean(v, axis=0).round(3).tolist(),
                       "sd": [None] + np.std(v, axis=0, ddof=1).round(3).tolist(),
                       "max": int(min(cps[0][f"layers.{pop}.weight"].shape))}
            for pop, v in per.items()}


def late_phase_split(tag_fmt, peaks, seeds=SEEDS):
    """What the late phase writes into the weights, split at the alignment peak.

    For each hidden population the weights are cut at the random-label peak
    of that population (``peaks``, epoch -> the same cut for both label
    conditions, so the two are compared at one moment): the *early* change is
    ``W(peak) - W(0)``, the *late* change ``W(100) - W(peak)``, on both the
    incoming and the outgoing side. Reported, mean and s.d. over seeds:

    ``rho_early``, ``rho_late``  local alignment of each change taken on its
        own -- the quadratic Grams of the incoming and outgoing increments.
    ``share_in``, ``share_out``  the late change's share of the final squared
        Frobenius norm, ``||W(100) - W(peak)||^2 / ||W(100)||^2``.
    ``diag_peak``, ``diag_end``  the share of ``||G_in||^2`` on its diagonal,
        at the peak and at epoch 100.

    This is the arithmetic behind panel b's reading of the late phase as
    dilution. The alignment of a sum is not a weighted mean of its parts'
    alignments, so these numbers support that reading; they do not decompose
    ``rho`` exactly.
    """
    from lib import alignment as A

    def rho(W_in, W_out):
        return float(A.pair(*A.grams(W_in, W_out)))

    def diag_share(W_in):
        G = W_in @ W_in.T
        return float(np.sum(np.diag(G) ** 2) / np.sum(G ** 2))

    rows = {pop: [] for pop in (0, 1)}
    for seed in seeds:
        path = os.path.join(ROOT, "runs", "mlp", tag_fmt.format(seed),
                            "training.pth")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        ep = list(payload["epochs"])
        for pop in rows:
            W = [[_ext(st, pop),
                  st[f"layers.{pop + 1}.weight"].numpy().astype(np.float64)]
                 for st in payload["checkpoints"]]
            (I0, O0), (Ip, Op), (Ie, Oe) = (W[0], W[ep.index(peaks[pop])],
                                            W[-1])
            rows[pop].append({
                "rho_early": rho(Ip - I0, Op - O0),
                "rho_late": rho(Ie - Ip, Oe - Op),
                "share_in": float(np.sum((Ie - Ip) ** 2) / np.sum(Ie ** 2)),
                "share_out": float(np.sum((Oe - Op) ** 2) / np.sum(Oe ** 2)),
                "diag_peak": diag_share(Ip), "diag_end": diag_share(Ie)})
    return {str(pop): {"peak_epoch": int(peaks[pop]),
                       **{k: {"mean": float(np.mean([r[k] for r in v])),
                              "sd": float(np.std([r[k] for r in v], ddof=1))}
                          for k in v[0]}}
            for pop, v in rows.items()}


def update_coupling(tag_fmt="512_128-relu-origin-rnd-s{}-e100", seeds=SEEDS,
                    n_samples=6000):
    """How strongly a cell's two updates move together (Figure 3a).

    The rule pairs the two sides of one neuron: ``du_i`` carries the factor
    ``<v_i, e> sigma'_i`` and ``dv_i`` the factor ``h_i``, and for a ReLU both
    vanish together when the cell is silent. So the sizes of the two updates
    should be correlated across cells, with the cell's own activity as the
    shared driver -- which is what makes the *first-order* alignment of
    Figure 2 (||u_i|| against ||v_i||) rather than the second-order one.

    Three readings of the same coupling, over the 512-unit layer:

    ``step``   one gradient step at initialisation, taken exactly -- the rule
               itself, before any training has confounded it.
    ``epoch``  the change in norm over the first epoch, which is what the
               optimiser actually applied.
    ``final``  the correlation of the norms themselves at epoch 100, i.e. the
               first-order alignment this coupling leaves behind.

    ``act_u`` / ``act_v`` correlate each update against the cell's mean
    activation, to show that the shared gate is the activity.
    """
    import torch.nn.functional as F

    from lib.data import as_arrays, mnist_datasets

    train, _ = mnist_datasets()
    X, y = as_arrays(train, max_samples=n_samples)
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32).reshape(len(X), -1)
    y = torch.as_tensor(np.asarray(y), dtype=torch.long)

    rows = {k: [] for k in ("step", "epoch", "final", "act_u", "act_v")}
    for seed in seeds:
        path = os.path.join(ROOT, "runs", "mlp", tag_fmt.format(seed),
                            "training.pth")
        cks = torch.load(path, map_location="cpu",
                         weights_only=False)["checkpoints"]
        c0, c1, cN = cks[0], cks[1], cks[-1]

        # -- one exact gradient step at initialisation ---------------------
        # The incoming update is the extended [dW | db]: the bias gradient
        # is taken with the weights'.
        ws = {k: c0[k].clone().requires_grad_(True) for k in
              ("layers.0.weight", "layers.1.weight", "layers.0.bias")}
        h = X
        for li in range(3):
            W = ws.get(f"layers.{li}.weight", c0[f"layers.{li}.weight"])
            h = h @ W.T + ws.get(f"layers.{li}.bias", c0[f"layers.{li}.bias"])
            if li == 0:
                act = h.detach().clamp(min=0).mean(0).numpy()
            if li < 2:
                h = torch.relu(h)
        g = torch.autograd.grad(F.cross_entropy(h, y), list(ws.values()))
        du = torch.cat([g[0], g[2][:, None]], 1).norm(dim=1).numpy()  # |du_i|
        dv = g[1].norm(dim=0).numpy()          # |dv_i|, outgoing
        rows["step"].append(np.corrcoef(du, dv)[0, 1])
        rows["act_u"].append(np.corrcoef(act, du)[0, 1])
        rows["act_v"].append(np.corrcoef(act, dv)[0, 1])

        # -- the first epoch, and where it ends up --------------------------
        def nrm(ck):
            return (np.linalg.norm(_ext(ck, 0), axis=1),
                    np.linalg.norm(ck["layers.1.weight"].numpy(), axis=0))

        (u0, v0), (u1, v1), (uN, vN) = nrm(c0), nrm(c1), nrm(cN)
        rows["epoch"].append(np.corrcoef(u1 - u0, v1 - v0)[0, 1])
        rows["final"].append(np.corrcoef(uN, vN)[0, 1])

    return {k: float(np.mean(v)) for k, v in rows.items()}


def loop_arrows(tag_fmt="512_128-relu-origin-rnd-s{}-e100", seeds=SEEDS,
                n_samples=6000, which=0):
    """The two directions of the ``G_in`` <-> ``G_out`` loop (Figure 3a).

    Take three consecutive layers, ``1 -> 2 -> 3``. For hidden cell ``i`` in
    layer 2, ``u_i`` is its row of ``W_in`` and ``v_i`` its column of
    ``W_out``; ``G_in`` and ``G_out`` are the quadratic (inner-product) Gram
    matrices of those two profiles, ``W_in W_in^T`` and ``W_out^T W_out`` --
    the same form Figures 2, 4 and 5 measure. Backpropagation carries each into the other's update,
    through a different mediator in each direction:

    (1) forward.  Cells with similar incoming weights fire alike, and the
        outgoing update ``dv_i ~ -delta_3 h_i`` is proportional to that
        activation, so they are taught similar outgoing profiles::

            G_in  ->  C_h (activation similarity)  ->  dG_out

        Nothing but the forward pass is needed for this one.

    (2) backward.  ``delta_2 = W_out^T delta_3``, so the error arriving at
        cell ``i`` is selected by ``v_i`` itself: cells with similar outgoing
        weights hear a similar error, and the incoming update
        ``du_i ~ -delta_{2,i} h_1`` copies that similarity::

            G_out  ->  C_delta (error similarity)  ->  dG_in

        This is the arrow that needs the transpose, and the one feedback
        alignment redirects.

    Measured at initialisation by default, where the two matrices are still
    unrelated, so each link is visible on its own and the same-side controls
    (``ctl_in``, ``ctl_out``) are the null. Every correlation is taken over the
    off-diagonal pairs of the 512-unit layer -- 130 816 of them -- and averaged
    over seeds. Set ``which=-1`` to read the same quantities at epoch 100,
    after the loop has run.
    """
    import torch.nn.functional as F

    from lib.data import as_arrays, mnist_datasets

    train, _ = mnist_datasets()
    X, y = as_arrays(train, max_samples=n_samples)
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32).reshape(len(X), -1)
    y = torch.as_tensor(np.asarray(y), dtype=torch.long)

    def off(M):
        """Off-diagonal entries of the quadratic Gram of the rows of ``M``.

        Not the cosine form: the rows are *not* normalised first. Every figure
        in the paper reads the same quantity, and the arrows this function
        measures are correlations between such matrices, so the choice has to
        match Figure 2's.
        """
        G = M @ M.T
        return G[np.triu_indices(len(G), 1)]

    def cor(a, b):
        return float(np.corrcoef(a, b)[0, 1])

    rows = {}
    for seed in seeds:
        path = os.path.join(ROOT, "runs", "mlp", tag_fmt.format(seed),
                            "training.pth")
        ck = torch.load(path, map_location="cpu",
                        weights_only=False)["checkpoints"][which]
        W = [ck[f"layers.{i}.weight"].clone().requires_grad_(True)
             for i in range(3)]
        b = [ck[f"layers.{i}.bias"] for i in range(3)]
        b[0] = b[0].clone().requires_grad_(True)     # du_i = [dw_i; db_i]
        z1 = X @ W[0].T + b[0]
        h1 = torch.relu(z1)
        out = torch.relu(h1 @ W[1].T + b[1]) @ W[2].T + b[2]
        gW1, gW2, d2, gb1 = (t.detach().numpy() for t in torch.autograd.grad(
            F.cross_entropy(out, y), [W[0], W[1], z1, b[0]]))
        gW1 = np.concatenate([gW1, gb1[:, None]], axis=1)

        G_in = off(_ext(ck, 0))                          # <u_i, u_j>
        G_out = off(ck["layers.1.weight"].numpy().T)     # <v_i, v_j>
        C_h = off(h1.detach().numpy().T)                 # fire alike
        C_d = off(d2.T)                                  # hear the same error
        dG_in = off(gW1)                                 # <du_i, du_j>
        dG_out = off(gW2.T)                              # <dv_i, dv_j>

        for k, v in (("fwd_act", cor(G_in, C_h)),
                     ("fwd_upd", cor(C_h, dG_out)),
                     ("fwd", cor(G_in, dG_out)),
                     ("bwd_err", cor(G_out, C_d)),
                     ("bwd_upd", cor(C_d, dG_in)),
                     ("bwd", cor(G_out, dG_in)),
                     ("ctl_in", cor(G_in, dG_in)),
                     ("ctl_out", cor(G_out, dG_out)),
                     ("aligned", cor(G_in, G_out))):
            rows.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in rows.items()}


def report(out, peaks):
    """What the panels will draw, printed so a rebuild can be checked by eye."""
    for lab in ("origin", "rndlab"):
        for pop, v in out["alignment"][lab].items():
            print(f"{lab:<7} {out['population_names'][int(pop)]:<22}"
                  f"2nd {v['direction'][0]:+.3f} -> {v['direction'][-1]:+.3f}"
                  f"   1st {v['magnitude'][0]:+.3f} -> {v['magnitude'][-1]:+.3f}")
    for pop, v in peaks.items():
        print(f"\nrandom labels, {out['population_names'][int(pop)]}: "
              f"2nd order peaks {v['peak']:+.3f} at epoch {v['epoch']} "
              f"(1st order there {v['first_order_at_peak']:+.3f}, train acc "
              f"{v['train_acc_at_peak']:.1f}%)\n  by epoch 100: 2nd "
              f"{v['end']:+.3f}, 1st {v['first_order_end']:+.3f}, train "
              f"{out['rndlab_train_acc_end']:.1f}%, test "
              f"{out['rndlab_test_acc_end']:.1f}%")
    for pop in ("0", "1"):
        for lab in ("origin", "rndlab"):
            n = out["norms"][lab][pop]
            print(f"{out['population_names'][int(pop)]:<22}{lab:<7} "
                  f"|u| x{n['u_at_peak']:.2f} at the peak -> "
                  f"x{n['u'][-1]:.2f} at epoch 100   |v| x{n['v_at_peak']:.2f} "
                  f"-> x{n['v'][-1]:.2f}")

    c = out["coupling"]
    print(f"\ncoupling of the two updates: one step at init {c['step']:+.3f}, "
          f"first epoch {c['epoch']:+.3f}, norms at epoch 100 {c['final']:+.3f}"
          f"\n  against the cell's activity: |du| {c['act_u']:+.3f}, "
          f"|dv| {c['act_v']:+.3f}")

    for lab in ("loop", "loop_end"):
        v = out[lab]
        print(f"\n{lab} ({'init' if lab == 'loop' else 'epoch 100'}): "
              f"G_in~G_out {v['aligned']:+.3f}"
              f"\n  forward   G_in ->C_h {v['fwd_act']:+.3f} ->dG_out "
              f"{v['fwd_upd']:+.3f}   overall {v['fwd']:+.3f} "
              f"(same-side control {v['ctl_out']:+.3f})"
              f"\n  backward  G_out->C_d {v['bwd_err']:+.3f} ->dG_in "
              f"{v['bwd_upd']:+.3f}   overall {v['bwd']:+.3f} "
              f"(same-side control {v['ctl_in']:+.3f})")

    # Panel c.
    print("\nquadratic form, final checkpoint, mean +/- 1 s.d. over seeds")
    print(f"{'arm':<18}{'pop':<4}{'n':>3}{'r_q':>16}{'r_q_fb':>16}"
          f"{'angle':>14}")
    for arm, v in out["feedback"].items():
        for pop, m in v["pops"].items():
            e = v["sd"][pop]
            print(f"{arm:<18}{pop:<4}{v['n_seeds']:>3}"
                  f"{m['r_q']:>+10.3f} {e['r_q']:>5.3f}"
                  f"{m['r_q_fb']:>+10.3f} {e['r_q_fb']:>5.3f}"
                  f"{m['angle']:>9.1f} {e['angle']:>4.1f}")


def main():
    # Panel c's input, from ``fig3/feedback_alignment.py``.
    fb_path = processed_json("fig3", "feedback_alignment")
    if not os.path.exists(fb_path):
        sys.exit(f"{fb_path} does not exist yet -- run "
                 f"code/fig3/feedback_alignment.py first.")
    out = {}

    # Every curve of panel b is read from the runs, every seed, so the mean
    # and the band under it come from one place. All three alignment
    # components are stored, and the figure draws "combined" -- the quadratic
    # Gram, the form every other figure also reads. The other two are the
    # decomposition the panel is about: the quadratic Gram factors exactly as
    # norm (*) cosine, so "direction" (cosine) is the genuinely pairwise part
    # and "magnitude" (the rank-1 outer product of the norms) carries one
    # number per neuron and nothing pairwise.
    (out["epochs"], out["alignment"], out["alignment_sd"], out["accuracy"],
     out["accuracy_sd"]) = label_curves()
    out["population_names"] = ["hidden 1 (512 units)", "hidden 2 (128 units)"]
    out["n_seeds"] = len(SEEDS)
    # Accuracy is stored once per epoch, alignment only at the saved ones.
    out["acc_epochs"] = list(range(len(out["accuracy"]["origin"]["train"])))

    # Where the random-label alignment turns over: the boundary between the
    # two phases, taken from the data rather than chosen.
    ep = np.array(out["epochs"])
    peaks = {}
    for pop in ("0", "1"):
        row = out["alignment"]["rndlab"][pop]
        a = np.array(row["combined"])
        i = int(np.argmax(a))
        peaks[pop] = {"epoch": int(ep[i]), "peak": float(a[i]),
                      "end": float(a[-1]),
                      "first_order_at_peak": float(row["magnitude"][i]),
                      "first_order_end": float(row["magnitude"][-1])}
        j = int(np.argmin(np.abs(np.array(out["acc_epochs"]) - ep[i])))
        peaks[pop]["train_acc_at_peak"] = out["accuracy"]["rndlab"]["train"][j]
    out["rndlab_peak"] = peaks
    out["rndlab_train_acc_end"] = out["accuracy"]["rndlab"]["train"][-1]
    out["rndlab_test_acc_end"] = out["accuracy"]["rndlab"]["test"][-1]

    # Weight magnitude over training, from the saved per-epoch checkpoints.
    # The two phases are about scale, not only about alignment: phase 2 barely
    # moves the second-order relation and grows the weights instead.
    out["norms"] = {lab: norm_trajectory(tag) for lab, tag in LABEL_TAGS}
    out["change_dim"] = {lab: change_dimension(tag) for lab, tag in LABEL_TAGS}
    cut = {int(p): peaks[p]["epoch"] for p in peaks}
    out["late_split"] = {lab: late_phase_split(tag, cut)
                         for lab, tag in LABEL_TAGS}
    for pop in ("0", "1"):
        i_pk = int(np.argmin(np.abs(ep - peaks[pop]["epoch"])))
        for lab in ("origin", "rndlab"):
            n = out["norms"][lab][pop]
            n["u_at_peak"] = n["u"][i_pk]
            n["v_at_peak"] = n["v"][i_pk]

    # How the two updates of one cell move together: the coupling drawn in 3a.
    out["coupling"] = update_coupling()
    # The loop itself: how each side's similarity ends up in the other side's
    # update. Read at init, where the two matrices are still unrelated, and
    # again at epoch 100 after the loop has run.
    out["loop"] = loop_arrows(which=0)
    out["loop_end"] = loop_arrows(which=-1)

    fb = json.load(open(fb_path))
    # Panel c is allowed to be on its own clock -- the feedback control is run
    # at Figure 2c's 20 epochs and 10 seeds so the two can be compared directly
    # -- but the figure must never be silent about it, so the clock is carried
    # into the JSON and the caption states it.
    out["feedback_epochs_trained"] = fb.get("epochs_trained")
    out["feedback_seeds"] = fb.get("seeds")
    if fb.get("epochs_trained") != 100 or list(fb.get("seeds", [])) != list(SEEDS):
        print("note: panel c is on a different clock from panel b -- feedback "
              "at epochs=%s seeds=%d, panel b at epochs=100 seeds=%d"
              % (fb.get("epochs_trained"), len(fb.get("seeds", [])), len(SEEDS)))
    # ``pops`` is the mean over seeds and ``sd`` the spread over the same
    # seeds, so the panel can draw both from one place and neither can drift
    # from the other.
    out["feedback"] = {
        arm: {"test_acc": float(np.mean(fb["runs"][arm]["test_acc"])),
              "n_seeds": len(fb["runs"][arm]["final"]["1"]),
              "pops": {pop: {k: mean_over_seeds(fb["runs"][arm]["final"][pop], k)
                             for k in KEYS}
                       for pop in ("1", "2")},
              "sd": {pop: {k: sd_over_seeds(fb["runs"][arm]["final"][pop], k)
                           for k in KEYS}
                     for pop in ("1", "2")}}
        for arm in FEEDBACK_ARMS if arm in fb["runs"]}
    out["feedback_epochs"] = fb["epochs"]
    out["feedback_traj"] = {
        arm: {pop: {k: np.mean(fb["runs"][arm]["trajectory"][pop][k], axis=0)
                           .round(5).tolist()
                    # Quadratic, as everywhere else.
                    for k in ("r_q", "r_q_fb", "angle")}
              for pop in ("1", "2")}
        for arm in FEEDBACK_ARMS if arm in fb["runs"]}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    write_json(out)
    report(out, peaks)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
