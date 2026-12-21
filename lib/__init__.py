"""FeedforwardAlignment: does an artificial network's wiring align the way a brain's does?

For a hidden population sitting between two weight matrices, the project asks
whether neurons that *receive* alike also *send* alike -- and whether that
alignment is created by training, needs a nonlinearity, and survives when the
task is replaced by memorization.

Modules
-------
config      run configuration, device selection, output paths
data        MNIST loading, the random-label control and the pixel remaps
models      the MLP, with configurable depth and activation
training    training loop with per-epoch checkpoints
feedback    feedback alignment: a fixed random matrix in place of ``W.T``
eprop       random e-prop: the output error broadcast to every layer
alignment   THE alignment readings -- r1/r/r_q and the coordinate-free
            ladder (KA, CKA, Bures, J, S_K), in torch float64.
similarity  similarity forms and the correlation helpers
subspace    global (basis-independent) alignment: eigenspace overlap,
            balancedness, commutators
conv        the same readings for a convolutional layer's channels
connectome  the four connectome loaders, the degree-preserving null, and
            the cells' biological strata
stats       the test of a connectome reading against its baseline
"""
