"""The falsifier: does the alignment need the transpose?

The mechanism is a coupling in the *shape* of the learning rule. Under
backpropagation the error entering a hidden layer is

    delta_h = W_post.T delta_out

so neuron i's incoming update is steered by row i of ``W_post.T`` -- its own
outgoing weight vector. Two neurons whose outgoing vectors are similar therefore
receive the same error signal and their incoming weights are driven to the same
place. On that account ``G_in`` comes to track ``G_out`` because **the backward
projection and the forward projection are the same object read twice.**

Feedback alignment replaces ``W_post.T`` with a fixed random ``B``. The forward
pass is untouched and the network still learns, but the two projections are now
different objects. That splits the single driving force into two, and lets the
question be asked directly:

    forward force   incoming weights are read out by W_post
    backward force  incoming weights are *steered* by B

Under backprop these are one thing, so nothing has to be reconciled. Under
feedback alignment they are reconciled -- if at all -- only because W_post
rotates towards B during learning (Lillicrap et al. 2016). So there are three
outcomes, and they are distinguishable:

  1. alignment disappears and stays away             -> the coupling is the mechanism
                                                        and it needs the transpose
  2. alignment survives at full strength immediately -> the mechanism is wrong
  3. alignment appears only as W_post turns towards B -> the mechanism is right and
                                                        more general than backprop:
                                                        what matters is that one
                                                        matrix gates both sides

The measurements that separate them are, per epoch and per hidden population:

    r(G_in, G_out)   the report's alignment: incoming against the *forward* matrix
    r(G_in, G_B)     incoming against the *backward* matrix -- what FA actually steers
    angle(W_post, B) the standard feedback-alignment angle, 90 degrees = unrelated

For a backprop run B is W_post.T by definition, so the second collapses onto the
first and the angle is 0. Those rows are printed too, as the degenerate case.

Reads the checkpoints from ``train_grid.py --grid feedback`` (the feedback
arm), ``--grid eprop`` (the e-prop arm) and ``--grid activation`` (the backprop
arm); no new training. Writes
``processed/fig3/feedback_alignment.json``, read by ``fig3/prepare.py`` and
``supp/supp3_dfa_prepare.py``.

    python code/fig3/feedback_alignment.py    # 10 seeds, 20 epochs, as trained
"""

from __future__ import annotations

import argparse, json, os, sys
import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]
from lib.config import RunConfig, processed_json
from lib.feedback import feedback_angle
from lib.models import build_model, get_weight_keys
from lib.alignment import extended
from lib.subspace import subspace_metrics
from lib.training import load_run, run_exists
from lib.alignment import alignment_and_participation

NAME = "feedback_alignment"
ACTS = ["relu"]
#: ``eprop-deriv`` is random e-prop (lib/eprop.py): the output error broadcast
#: to each population through its own fixed random B, gated by Bellec's
#: eligibility trace, phi'(a) times pre. ReLU only -- see
#: ``train_grid.py --grid eprop`` for why the Hebbian trace was dropped.
RULES = ["backprop", "feedback", "eprop-deriv"]
HIDDEN = (512, 128)


def measure(state, keys, pop, feedback=None):
    """Everything for one hidden population at one checkpoint.

    ``pop`` is 1-based. ``feedback`` is the fixed backward matrix that steers
    this population's incoming weights, or None for a backprop run, in which
    case the backward matrix *is* ``W_post`` and the two readings coincide.
    """
    # The incoming side is the extended [W | b] (``lib.alignment.extended``);
    # the outgoing and the feedback matrices have no bias column.
    W_pre = extended(state[keys[pop - 1]],
                     state[keys[pop - 1].replace(".weight", ".bias")])
    W_post = state[keys[pop]]
    m = alignment_and_participation(W_pre, W_post)
    sm = subspace_metrics(W_pre, W_post)
    out = {"r": m["r"], "r_q": m["r_q"], "r1": m["r1"],
           "participation": m["participation"], "overlap": sm["overlap"],
           "overlap_chance": sm["overlap_chance"]}

    B = W_post if feedback is None else feedback
    # Same computation with the backward matrix in place of the forward one:
    # does the incoming similarity track what is *steering* it?
    mb = alignment_and_participation(W_pre, B)
    out["r_fb"] = mb["r"]
    out["r_q_fb"] = mb["r_q"]
    # An e-prop B is [d_out, h]: the shape of W_post at the last population
    # only. Elsewhere the two are different kinds of matrix and have no angle.
    if feedback is None:
        out["angle"] = 0.0
    elif tuple(np.shape(B)) == tuple(np.shape(W_post)):
        out["angle"] = feedback_angle(W_post, B)
    else:
        out["angle"] = float("nan")
    # How much of G_out is already explained by G_B -- the forward matrix turning
    # towards the backward one, read pairwise rather than as a single angle.
    out["r_out_fb"] = alignment_and_participation(np.asarray(W_post).T, B)["r"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--save-every", type=int, default=1)
    args = p.parse_args()
    hidden = HIDDEN

    def cfg_for(act, rule, seed):
        return RunConfig(hidden_sizes=hidden, activation=act, random_labels=False,
                         seed=seed, epochs=args.epochs, save_every=args.save_every,
                         feedback=(rule == "feedback"),
                         eprop=(rule.split("-", 1)[1] if rule.startswith("eprop")
                                else "none"))

    have = {(a, r): [s for s in args.seeds
                     if run_exists(cfg_for(a, r, s).dir(create=False))]
            for a in ACTS for r in RULES}
    grid = {"backprop": "activation", "feedback": "feedback",
            "eprop-deriv": "eprop"}
    short = [k for k, v in have.items() if len(v) < len(args.seeds)]
    if short:
        sys.exit("Missing runs: " + ", ".join(f"{a}|{r}" for a, r in short)
                 + "\n" + "\n".join(
                     f"  python code/simulations/mlp/train_grid.py --grid "
                     f"{grid[r]} --epochs {args.epochs} --save-every "
                     f"{args.save_every} --seeds "
                     + " ".join(str(s) for s in args.seeds)
                     for r in sorted({r for _, r in short})))
    arms = list(have)

    keys = get_weight_keys(build_model(cfg_for("relu", "backprop", args.seeds[0])))
    n_pop = len(keys) - 1
    out = {"activations": ACTS, "rules": RULES, "seeds": args.seeds,
           "hidden_sizes": list(hidden), "epochs_trained": args.epochs,
           "population_names": [f"hidden {i+1} ({hidden[i]} units)" for i in range(n_pop)],
           "arm_seeds": {f"{a}|{r}": have[(a, r)] for a, r in arms}, "runs": {}}

    print(f"\nfeedback alignment against backpropagation, {hidden[0]}-{hidden[1]}, "
          f"true labels\n")
    print(f"{'run':<20}{'pop':>4}{'n':>3}{'r(in,out)':>11}{'r(in,B)':>9}"
          f"{'angle':>8}{'r_q':>8}{'r_q(B)':>8}{'p':>7}{'overlap':>9}{'test acc':>10}")

    for act, rule in arms:
        per_pop = {i: [] for i in range(1, n_pop + 1)}
        # ``measure`` returns both forms at every checkpoint; both are kept per
        # epoch: the figures draw the quadratic ones.
        traj = {i: {k: [] for k in ("r", "r_q", "r_fb", "r_q_fb",
                                    "angle", "participation", "r_out_fb")}
                for i in range(1, n_pop + 1)}
        accs = []
        for seed in have[(act, rule)]:
            payload = load_run(cfg_for(act, rule, seed).dir())
            out.setdefault("epochs", list(payload["epochs"]))
            accs.append(payload["test_acc"][-1])
            fbs = payload["checkpoints"][-1]
            for pop in range(1, n_pop + 1):
                fb = fbs.get(f"feedback_{pop}") if rule != "backprop" else None
                per_pop[pop].append(measure(payload["checkpoints"][-1], keys, pop, fb))
                series = [measure(st, keys, pop, fb) for st in payload["checkpoints"]]
                for k in traj[pop]:
                    traj[pop][k].append([m[k] for m in series])
        out["runs"][f"{act}|{rule}"] = {
            "final": {str(i): per_pop[i] for i in range(1, n_pop + 1)},
            "trajectory": {str(i): traj[i] for i in range(1, n_pop + 1)},
            "test_acc": accs}
        for pop in range(1, n_pop + 1):
            f = lambda n: float(np.mean([d[n] for d in per_pop[pop]]))
            print(f"{act + '/' + rule:<20}{pop:>4}{len(have[(act, rule)]):>3}"
                  f"{f('r'):>+11.3f}{f('r_fb'):>+9.3f}{f('angle'):>8.1f}"
                  f"{f('r_q'):>+8.3f}{f('r_q_fb'):>+8.3f}"
                  f"{f('participation'):>7.2f}{f('overlap'):>9.3f}"
                  f"{np.mean(accs):>9.2f}%")

    # ---- the reconciliation question, stated as a number -------------------
    print("\nreconciliation: does the forward alignment follow the forward matrix "
          "turning towards the backward one?")
    recon = {}
    for act, rule in arms:
        if rule == "backprop":
            continue
        key = f"{act}|{rule}"
        for pop in range(1, n_pop + 1):
            t = out["runs"][key]["trajectory"][str(pop)]
            r = np.mean(t["r"], axis=0)
            ang = np.mean(t["angle"], axis=0)
            rfb = np.mean(t["r_fb"], axis=0)
            # Spearman would be safer against the curvature, but the sign and
            # size are what matter and Pearson is enough to state it.
            c_ang = float(np.corrcoef(r, ang)[0, 1])
            c_fb = float(np.corrcoef(r, rfb)[0, 1])
            # The feedback arm keeps the key it has always had.
            recon[f"{act}|pop{pop}" if rule == "feedback"
                  else f"{act}|{rule}|pop{pop}"] = {
                "angle_start": float(ang[0]), "angle_end": float(ang[-1]),
                "r_start": float(r[0]), "r_end": float(r[-1]),
                "r_fb_start": float(rfb[0]), "r_fb_end": float(rfb[-1]),
                "corr_r_angle": c_ang, "corr_r_rfb": c_fb}
            print(f"  {act + '/' + rule:<20} pop{pop}  angle {ang[0]:5.1f} -> {ang[-1]:5.1f} deg   "
                  f"r(in,out) {r[0]:+.3f} -> {r[-1]:+.3f}   "
                  f"r(in,B) {rfb[0]:+.3f} -> {rfb[-1]:+.3f}   "
                  f"corr(r, angle) {c_ang:+.2f}")
    out["reconciliation"] = recon

    path = processed_json("fig3", NAME)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
