"""The alignment readings, in one place.

Everything the project reports about a hidden population is one of the
quantities defined here, computed off the same two Gram matrices::

    G_in  = W_pre W_pre^T      how similarly the h neurons receive
    G_out = W_post^T W_post    how similarly the same h neurons send

There is one implementation, written in torch float64; the primitive notions
return a 0-d tensor (``float(pair(G_in, G_out))`` for a number), and ``ladder``
and :func:`alignment_and_participation` wrap them up as plain floats for the
JSON.

The two families, and why the split matters
-------------------------------------------
**Neuron-basis notions** (:func:`strength`, :func:`pair`) are
written in the standard basis of the hidden layer. A relabelling of the neurons
is the only freedom they have; any other change of basis moves them. That is
what makes them the right reading when something outside the network says what
a neuron *is* -- a channel, a cell -- and the wrong one when nothing does.

**Coordinate-free notions** (:func:`kernel_alignment`, :func:`cka`,
:func:`bures`, :func:`commutator`, :func:`subspace_overlap`) survive any common
orthonormal change of the hidden basis, because ``W_pre -> Q W_pre`` and
``W_post -> W_post Q^T`` send both Grams to ``Q G Q^T`` together.

Conventions fixed here, once
----------------------------
* **float64 throughout.** Checkpoints are float32; every entry point casts.
* **Quadratic form.** ``G = W W^T`` keeps the magnitudes. The cosine form
  (:func:`cos_gram`) divides them out; the two answer different questions and
  :func:`alignment_and_participation` reports both plus the ratio between them.
* **Strict upper triangle.** Pairwise correlations run over the ``h(h-1)/2``
  unordered pairs, each once, diagonal excluded -- the diagonal is the
  first-order quantity and is reported separately as :func:`first_order_r`.
* **First order on the norms.** Every first-order reading correlates
  ``||u_i||`` with ``||v_i||``, never their squares: :func:`first_order_r` off
  the weights, :func:`strength` off the Grams (the root of the diagonal). The
  squared diagonals appear only inside identities that need them (Figure 4's
  split of KA, ``orbit.mass``).
* **Symmetrised before any eigendecomposition.** ``0.5 (M + M^T)`` costs
  nothing and keeps a Gram that has drifted by rounding from producing complex
  eigenvalues.
"""

from __future__ import annotations

import numpy as np
import torch

from .subspace import participation_ratio

__all__ = [
    "as_t", "grams", "norms", "offdiag", "cos_gram",
    "strength", "pair",
    "kernel_alignment", "cka", "bures", "commutator", "subspace_overlap",
    "first_order_r", "eig_desc", "random_orthonormal", "ladder", "alignment_and_participation", "extended",
    "incoming",
]

EPS = 1e-12


# --------------------------------------------------------------- conversion
def as_t(M) -> torch.Tensor:
    """``M`` as a float64 torch tensor, whatever it arrived as."""
    if isinstance(M, torch.Tensor):
        return M.to(torch.float64)
    return torch.as_tensor(np.asarray(M, dtype=np.float64))


# ------------------------------------------------------- the incoming vector
def extended(W_pre, b_pre) -> torch.Tensor:
    """``[W_pre | b_pre]``: each neuron's incoming vector with its bias appended.

    The bias is the weight from a constant input, so neuron ``i``'s incoming
    vector is ``u_i = [w_i; b_i]`` and ``G_in = W~ W~^T = W W^T + b b^T``. Every
    reading of a network in this project is taken on it -- the Grams, the
    norms ``||u_i||``, the subspaces -- because the derivations
    are exact in this form and not otherwise: ``W~ h~ = W h + b = a``, the
    pre-activation, so the update of ``G_in`` is written in ``a``; and gradient
    flow conserves ``G_out - G~_in`` for a linear layer and
    ``||v_i||^2 - ||u_i||^2`` per neuron for a ReLU one only with the bias
    included. The outgoing vector ``v_i``, column ``i`` of ``W_post``, has no
    bias term: the next layer's bias belongs to its own units.

    Rotating the hidden basis must rotate the bias with the weights
    (``b -> Q b``) for ``G_in -> Q G_in Q^T`` to hold.
    """
    W, b = as_t(W_pre), as_t(b_pre).reshape(-1, 1)
    return torch.cat([W, b], dim=1)


def incoming(state, k) -> torch.Tensor:
    """Population ``k``'s extended incoming matrix, from ``layers.k.*``."""
    return extended(state[f"layers.{k}.weight"], state[f"layers.{k}.bias"])


# ------------------------------------------------------------ the two Grams
def grams(W_pre, W_post):
    """``(G_in, G_out)`` for the population between ``W_pre`` and ``W_post``.

    ``W_pre`` is ``[h, d_in]`` and ``W_post`` is ``[d_out, h]``, so the neurons
    are the rows of the first and the *columns* of the second -- which is why
    ``G_out`` transposes and ``G_in`` does not.
    """
    A, B = as_t(W_pre), as_t(W_post).T
    return A @ A.T, B @ B.T


def cos_gram(X) -> torch.Tensor:
    """Row-cosine similarity of ``X``; a zero row stays zero rather than NaN.

    The Gram factors exactly as ``<w_i, w_j> = ||w_i|| ||w_j|| cos(w_i, w_j)``,
    so the cosine form is the same relation with the first-order factor
    removed and every pair voting equally.
    """
    X = as_t(X)
    n = X.norm(dim=1, keepdim=True)
    Xn = X / torch.where(n == 0, torch.ones_like(n), n)
    return Xn @ Xn.T


def norms(W_pre, W_post):
    """The first-order pair: how much each neuron receives, and how much it sends."""
    return as_t(W_pre).norm(dim=1), as_t(W_post).norm(dim=0)


def offdiag(M) -> torch.Tensor:
    """The strict upper triangle, flattened: every unordered pair exactly once."""
    M = as_t(M)
    i, j = torch.triu_indices(M.shape[0], M.shape[0], offset=1).unbind()
    return M[i, j]


def _corr(a, b) -> torch.Tensor:
    a, b = a - a.mean(), b - b.mean()
    return (a @ b) / (a.norm() * b.norm() + EPS)


# ------------------------------------------------- notions in the neuron basis
def strength(X, Y) -> torch.Tensor:
    """First order: do the same neurons receive a lot and send a lot?

    ``corr_i(||u_i||, ||v_i||)``, read off the quadratic Grams as the roots of
    their diagonals, so it equals :func:`first_order_r` on the weights. A
    Gram's diagonal is non-negative, so the root is real; the clamp guards
    against an entry that is exactly zero.
    """
    dx = torch.diagonal(as_t(X)).clamp_min(1e-30).sqrt()
    dy = torch.diagonal(as_t(Y)).clamp_min(1e-30).sqrt()
    return _corr(dx, dy)


def pair(X, Y) -> torch.Tensor:
    """Second order: the project's headline reading.

    Pearson correlation of the two strict upper triangles -- do the pairs that
    share inputs also share outputs?
    """
    return _corr(offdiag(X), offdiag(Y))


def first_order_r(W_pre, W_post) -> float:
    """``corr_i(||u_i||, ||v_i||)`` over the h neurons, straight off the weights."""
    a, b = norms(W_pre, W_post)
    return float(_corr(a, b))


# -------------------------------------------------------- coordinate-free notions
def kernel_alignment(X, Y) -> torch.Tensor:
    """``tr(XY) / (||X||_F ||Y||_F)``. One exactly when ``Y = aX``, ``a > 0``.

    An inner product between the two operators, so it is untouched by any common
    orthonormal conjugation and by independent positive rescaling of either.
    """
    X, Y = as_t(X), as_t(Y)
    return (X * Y).sum() / (X.norm() * Y.norm() + EPS)


def cka(X, Y) -> torch.Tensor:
    """:func:`kernel_alignment` on the *centred* Grams.

    Centring removes the shared mean level that makes two unrelated
    nonnegative Grams look alike, so this is the stricter of the two.
    """
    X, Y = as_t(X), as_t(Y)
    n = X.shape[0]
    H = torch.eye(n, dtype=X.dtype, device=X.device) - 1.0 / n
    Xc, Yc = H @ X @ H, H @ Y @ H
    return (Xc * Yc).sum() / (Xc.norm() * Yc.norm() + EPS)


def _psd_sqrt(M) -> torch.Tensor:
    w, V = torch.linalg.eigh(0.5 * (M + M.T))
    return V @ torch.diag(w.clamp(min=0).sqrt()) @ V.T


def bures(X, Y) -> torch.Tensor:
    """Trace-normalised PSD fidelity ``[tr sqrt(sqrt(r) s sqrt(r))]^2``, in ``[0, 1]``.

    One exactly when the two *normalised* operators are equal. Unlike the
    correlations this is a distance between the Grams as operators, and like the
    rest of this group it survives any common rotation of the layer.

    Accurate to about 3e-9, not to machine precision, whenever a Gram is rank
    deficient -- which ``G_out = W_post^T W_post`` always is when the readout is
    narrower than the layer. The sum runs over ``sqrt`` of eigenvalues that are
    exactly zero in exact arithmetic, and ``sqrt`` turns a 1e-17 difference
    between two LAPACK drivers into 3e-9. With both Grams full rank the same
    code agrees to 1e-15. Three decimals is the honest precision to report.
    """
    X, Y = as_t(X), as_t(Y)
    r = _psd_sqrt(X / torch.trace(X))
    mid = r @ (Y / torch.trace(Y)) @ r
    w = torch.linalg.eigvalsh(0.5 * (mid + mid.T))
    return torch.clamp(w.clamp(min=0).sqrt().sum() ** 2, max=1.0)


def commutator(X, Y) -> torch.Tensor:
    """``||XY - YX||_F / (||X||_F ||Y||_F)``. Zero exactly when they commute.

    Reported as ``J``, and it runs the other way from the rest: zero is perfect.
    Two symmetric matrices commute iff one complete eigenbasis diagonalises
    both, so this asks whether the layer *has* a shared set of modes at all --
    a weaker question than whether the leading ones agree, which is
    :func:`subspace_overlap`.
    """
    X, Y = as_t(X), as_t(Y)
    return (X @ Y - Y @ X).norm() / (X.norm() * Y.norm() + EPS)


def eig_desc(M):
    """``(values, vectors)`` of a symmetrised ``M``, in descending order."""
    M = as_t(M)
    w, V = torch.linalg.eigh(0.5 * (M + M.T))
    o = torch.argsort(w, descending=True)
    return w[o], V[:, o]


def subspace_overlap(X, Y, k: int) -> torch.Tensor:
    """``||U_k^T V_k||_F^2 / k``: how far the two leading ``k``-spaces agree.

    One when the subspaces coincide, ``k/h`` on average for two independent
    draws -- so the chance level depends on ``k`` and ``h`` and has to be quoted
    with the number. Callers that need it rescaled against chance should use
    ``(s - k/h) / (1 - k/h)``.
    """
    U = eig_desc(X)[1][:, :k]
    V = eig_desc(Y)[1][:, :k]
    return (U.T @ V).norm() ** 2 / k


def random_orthonormal(h: int, rng) -> np.ndarray:
    """Haar on the full orthonormal group ``O(h)``, both components.

    The sign correction is what makes it Haar rather than decoration
    (Mezzadri 2007): LAPACK's Householder QR of an ``h x h`` matrix applies
    ``h - 1`` reflectors, so the raw ``Q`` has determinant ``(-1)^(h-1)``
    deterministically -- at ``h = 128`` every raw draw is a reflection and not
    one is a proper rotation. Rescaling the columns by the signs of ``R``'s
    diagonal gives both components at about half each.

    Named for the group and not for "rotation", because the group is what the
    claim is about: the second-order reading is concentrated under any
    orthonormal change of the hidden basis, reflections included, and it is
    worth the reader knowing that reflections were in the sample.
    """
    Q, R = np.linalg.qr(rng.normal(size=(h, h)))
    return Q * np.sign(np.diag(R))


def ladder(G_in, G_out, k: int) -> dict:
    """Every coordinate-free notion plus ``pair``, as plain floats."""
    return {
        "pcor": float(pair(G_in, G_out)),
        "cka": float(cka(G_in, G_out)),
        "ka": float(kernel_alignment(G_in, G_out)),
        "bures": float(bures(G_in, G_out)),
        "comm": float(commutator(G_in, G_out)),
        "overlap": float(subspace_overlap(G_in, G_out, k)),
    }


# -------------------------------------------------- the three alignments, at once
def alignment_and_participation(W_pre, W_post) -> dict:
    """The two decompositions of the alignment, in one call.

    **First order, within a matrix.** Each neuron has one incoming and one
    outgoing magnitude, and "do strongly-driven neurons drive strongly" is the
    correlation between those two profiles over the h neurons::

        r1 = corr_i( ||u_i|| , ||v_i|| )

    Reported as the first-order quantity it is. (Building the rank-1 matrix
    ``outer(n, n)`` and correlating it pairwise gives the same number wearing
    a pairwise costume, with a null far too narrow to read.)

    **Second order, across the two matrices.** The pairwise question has two
    forms, and the choice inside the entries is the same choice across them::

        r    cosine form     -- magnitudes divided out; every pair votes equally
        r_q  quadratic form  -- magnitudes kept; the average is usage-weighted

    Their ratio ``dilution = r / r_q`` is what the one-neuron-one-vote
    convention costs, and it sits at 1 exactly while a layer uses most of its
    units. The quantity that says which regime you are in is the participation,
    the spread of the same magnitudes that the first decomposition factors
    out::

        u_i = ||u_i|| ||v_i||        p = PR(u) / h

    ``r`` also needs the entries themselves to be inhomogeneous: it divides by
    their spread, and h directions drawn at random in d dimensions already give
    cosines of s.d. ``1/sqrt(d)``. That floor is what ``snr_in``/``snr_out``
    report -- the observed spread in units of it, so 1 means "no more structure
    than random directions have".
    """
    W1, W2 = as_t(W_pre), as_t(W_post)
    n_in, n_out = W1.norm(dim=1), W2.norm(dim=0)
    u = n_in * n_out
    h = int(u.shape[0])

    x = offdiag(cos_gram(W1))
    y = offdiag(cos_gram(W2.T))
    r = float(_corr(x, y))
    r_q = float(pair(W1 @ W1.T, W2.T @ W2))
    r1 = float(_corr(n_in, n_out))

    d_in, d_out = int(W1.shape[1]), int(W2.shape[0])
    # ddof = 0: the population spread of the entries that are there, not an
    # estimate of a wider one. `participation_ratio` drops non-positive values,
    # which is why it is imported rather than inlined.
    sd_in = float(x.std(unbiased=False))
    sd_out = float(y.std(unbiased=False))
    return {"r": r, "r_q": r_q, "r1": r1,
            "dilution": float(r / r_q) if r_q else float("nan"),
            "participation": participation_ratio(u.numpy()) / h, "h": h,
            "sd_in": sd_in, "sd_out": sd_out,
            "snr_in": sd_in * float(np.sqrt(d_in)),
            "snr_out": sd_out * float(np.sqrt(d_out))}
