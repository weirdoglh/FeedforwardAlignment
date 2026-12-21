"""Train the runs the analyses read. Idempotent -- cached runs are skipped.

Every run is an MLP on MNIST trained with Adam (lr 5e-4), hidden layers
512-128 except in the size sweep. The grids, selected with ``--grid``:

    activation     ReLU and identity x label condition x seed. Figures 2 and
                   3 and Supplementary Figure 2; ``identity`` makes the MLP a
                   single linear map, the random-label arm is the
                   memorization control.
    feedback       feedback alignment, ReLU. Figure 3.
    eprop          random e-prop, ReLU. Figure 3 and Supplementary Figure 3.
    fig4           three activations x seed, true labels. Figure 4 and
                   Supplementary Figure 4.
    fig5a_size     hidden-layer sizes. Figure 5a.
    fig5a_density  connection density into the second hidden layer. Figure 5a.
    inputdist      log-normal pixel intensity remaps. Figure 5b.
    init           log-normal weight initialisations. Figure 5b.
    init_scale     the log-normal initialisation scaled up. Figure 5b.

The commands, with the epochs, checkpoint strides and seeds each figure reads,
are in README.md, e.g.

    python code/simulations/mlp/train_grid.py --grid fig4 --epochs 20 \
        --save-every 1 --seeds 0 1 2 3 4 5 6 7 8 9
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time

_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(_ROOT, "lib")):
    _ROOT = os.path.dirname(_ROOT)
# `lib` for the shared functions, `code` so one script can import another
# by the folder it lives in -- `from fig4 import prepare`, never a bare name.
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "code")]

from lib.config import RunConfig, default_device
from lib.training import train_or_load

HIDDEN = (512, 128)
LR = 5e-4

ACTIVATIONS = ["relu", "identity"]
LABEL_MODES = [False, True]  # False = true labels, True = shuffled labels

#: Log-normal remaps of the non-zero pixels' intensities, at shape parameters
#: 0.5-3; each preserves the pixels' rank order, so spatial structure is
#: untouched. Three names predate the ``lognormal-<sigma>`` spelling.
INPUT_DISTS = ["lognormal-0.5", "lognormal", "lognormal-1.5", "lognormal_heavy",
               "lognormal-2.5", "lognormal_extreme"]


def activation_grid(args):
    for activation, random_labels, seed in itertools.product(
        ACTIVATIONS, LABEL_MODES, args.seeds
    ):
        yield RunConfig(
            hidden_sizes=HIDDEN, activation=activation,
            random_labels=random_labels, seed=seed, epochs=args.epochs,
            lr=LR, save_every=args.save_every,
        )


def inputdist_grid(args):
    for dist, seed in itertools.product(INPUT_DISTS, args.seeds):
        yield RunConfig(
            hidden_sizes=HIDDEN, activation="relu",
            random_labels=False, seed=seed, epochs=args.epochs,
            lr=LR, save_every=args.save_every, input_transform=dist,
        )


#: Heavy-tailed weight initializations: ``entry-s`` gives log-normal tails
#: within a neuron, at six strengths, the pixel sweep's shape parameters, so
#: Figure 5b's weight sweep is a curve, not a line between two extremes.
INIT_MODES = ["entry-0.5", "entry-1", "entry-1.5", "entry-2", "entry-2.5",
              "entry-3"]


def init_grid(args):
    for mode, seed in itertools.product(INIT_MODES, args.seeds):
        yield RunConfig(
            hidden_sizes=HIDDEN, activation="relu",
            random_labels=False, seed=seed, epochs=args.epochs,
            lr=LR, save_every=args.save_every, init_mode=mode,
        )


#: The *size* of the initialisation, as opposed to its shape. Every mode in
#: INIT_MODES is rescaled to the default's standard deviation, so none of them
#: answers "what if the weights simply started larger?". "@<c>" multiplies every
#: weight by c after the mode is applied; c = 1 is the run the init grid
#: already trained, so it is not repeated here.
INIT_SCALE_SHAPES = ["entry-2"]
INIT_SCALES = [2.0, 4.0, 8.0]


def init_scale_grid(args):
    for shape, c, seed in itertools.product(INIT_SCALE_SHAPES, INIT_SCALES,
                                            args.seeds):
        yield RunConfig(
            hidden_sizes=HIDDEN, activation="relu",
            random_labels=False, seed=seed, epochs=args.epochs,
            lr=LR, save_every=args.save_every,
            init_mode=f"{shape}@{c:g}",
        )


#: Figure 5a's connection density: synapses per *second*-hidden-layer neuron,
#: out of the 512 the first hidden layer offers. This thins ``W_pre`` of the
#: very layer the panel measures, so the density is a property of the matrix
#: whose Gram the alignment is computed from.
#:
#: Thirteen values, because the panel puts the density on its x axis and a
#: sweep read as a *curve* needs the gaps filled. 512 is dense and is not
#: listed: that is the default run the size grid already trains.
DENSITIES = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384]


def fig5a_density_grid(args):
    for k, seed in itertools.product(DENSITIES, args.seeds):
        yield RunConfig(
            hidden_sizes=(512, 128), activation="relu", random_labels=False,
            seed=seed, epochs=args.epochs, lr=LR,
            save_every=args.save_every, in_degree=k, in_degree_layer=1,
        )


#: Figure 4's spread of activations, true labels only. The panel asks what a
#: nonlinearity has to *do* for a neuron-wise alignment to mean anything, by
#: the symmetry of the hidden layer it leaves intact:
#:
#:     identity   the whole general linear group -- the score is a gauge choice
#:     sigmoid    saturating, not odd     -> permutations
#:     relu       one-sided, homogeneous  -> permutations and positive scalings
#:
#: The random-label arm is not here: Figure 4 plots trained networks, and the
#: memorisation control is Figure 3's.
FIG4_ACTS = ["identity", "sigmoid", "relu"]


def fig4_grid(args):
    for act, seed in itertools.product(FIG4_ACTS, args.seeds):
        yield RunConfig(
            hidden_sizes=HIDDEN, activation=act,
            random_labels=False, seed=seed, epochs=args.epochs,
            lr=LR, save_every=args.save_every,
        )


#: Figure 5a's size sweep, ReLU and true labels, at Figure 4's clock.
#:
#: The dimensional claim panel a arrives at is about the *readout*: how much of
#: a layer's incoming structure falls inside the subspace the next layer can
#: see. The number that sets that at initialisation is ``k/(k+h-1)``, the
#: diagonal's share of ``G_out``'s squared norm, where ``k`` is the width of
#: whatever reads the layer. So the experiment is a shape sweep, and it moves
#: the two hidden layers' readout dimensions in opposite directions at once:
#:
#:   layer 0 (512 -> h2)   is read by h2, so k = h2 runs 16 .. 2048
#:   layer 1 (h2  -> 10)   is read by the classifier, so k = 10 always,
#:                         while its own width h runs 16 .. 2048
#:
#: FIG5A_SHAPE is that sweep; FIG5A_INPUT is the other side, holding the
#: measured layer's readout fixed at 128 and moving what feeds it instead, so
#: that "the readout dimension" can be told apart from "the layer is bigger".
FIG5A_SHAPE = [(512, h2) for h2 in (16, 32, 64, 128, 256, 512, 1024, 2048)]
FIG5A_INPUT = [(h1, 128) for h1 in (64, 128, 256, 512, 1024)]


def fig5a_size_grid(args):
    seen = set()
    for hidden, seed in itertools.product(FIG5A_SHAPE + FIG5A_INPUT,
                                          args.seeds):
        if (hidden, seed) in seen:      # (512, 128) is in both sweeps
            continue
        seen.add((hidden, seed))
        yield RunConfig(
            hidden_sizes=hidden, activation="relu", random_labels=False,
            seed=seed, epochs=args.epochs, lr=LR,
            save_every=args.save_every,
        )


def feedback_grid(args):
    """Feedback alignment: the backward pass uses a fixed random B, not W.T.

    The backprop arms of this comparison are the activation grid's true-label
    runs, so only the feedback arms are trained here.
    """
    for seed in args.seeds:
        yield RunConfig(
            hidden_sizes=HIDDEN, activation="relu",
            random_labels=False, seed=seed, epochs=args.epochs,
            lr=LR, save_every=args.save_every, feedback=True,
        )


#: Eligibility traces the ``eprop`` grid trains. A Hebbian trace (post times
#: pre) is not used: its postsynaptic gain is the neuron's own activity, which
#: at h2 concentrated learning in a few neurons (26% dead, 90% test accuracy),
#: so its alignment read co-activity rather than the error pathway.
EPROP_ELIGIBILITIES = ["deriv"]


def eprop_grid(args):
    """Random e-prop with Bellec's eligibility trace, phi'(a) times pre. ReLU
    only -- with ``identity`` the rule is plain DFA.

    Run at the feedback grid's clock so the arms compare directly:
    ``--epochs 20 --save-every 1 --seeds 0 1 2 3 4 5 6 7 8 9``.
    """
    for elig, seed in itertools.product(EPROP_ELIGIBILITIES, args.seeds):
        yield RunConfig(
            hidden_sizes=HIDDEN, activation="relu",
            random_labels=False, seed=seed, epochs=args.epochs,
            lr=LR, save_every=args.save_every, eprop=elig,
        )


GRIDS = {"activation": activation_grid,
         "feedback": feedback_grid,
         "eprop": eprop_grid,
         "fig4": fig4_grid,
         "fig5a_size": fig5a_size_grid,
         "fig5a_density": fig5a_density_grid,
         "inputdist": inputdist_grid,
         "init": init_grid,
         "init_scale": init_scale_grid}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid", choices=sorted(GRIDS), default="activation")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--save-every", type=int, default=2,
                   help="checkpoint stride; epochs 0-5 and the last are always kept")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--force", action="store_true", help="retrain even if cached")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--shard", default="0/1",
                   help="k/n: train every n-th run starting at k, so n processes "
                        "can split one grid")
    args = p.parse_args()

    k, n = (int(x) for x in args.shard.split("/"))
    configs = list(GRIDS[args.grid](args))[k::n]
    print(f"device: {default_device()}")
    print(f"grid '{args.grid}': {len(configs)} runs x {args.epochs} epochs\n")

    start = time.time()
    for i, cfg in enumerate(configs, 1):
        print(f"--- [{i}/{len(configs)}] {cfg.tag}")
        payload = train_or_load(cfg, force=args.force, show_progress=not args.quiet)
        status = "cached" if payload.get("cached") else "trained"
        print(f"    {status}: train acc {payload['train_acc'][-1]:.2f}%, "
              f"test acc {payload['test_acc'][-1]:.2f}%\n")

    print(f"grid '{args.grid}' complete in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
