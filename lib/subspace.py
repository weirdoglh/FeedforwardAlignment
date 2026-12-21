"""Global (subspace) alignment, as opposed to the neuron-wise kind.

Everything else in this project measures alignment *locally*: it correlates
``G_in`` and ``G_out`` entry by entry, so it asks whether individual neuron
pairs that receive alike also send alike. That statistic is tied to the standard
basis of the hidden layer -- rotate the hidden representation by an orthogonal
``Q`` (absorbing ``Q`` into both weight matrices leaves a linear network's
function untouched) and it changes freely.

Deep linear network theory predicts a *global* constraint instead. Under
gradient flow the difference

    W_pre W_pre^T  -  W_post^T W_post

is conserved exactly, so the two Grams stay balanced up to their initial offset
and end up sharing an eigenbasis. That is a statement about subspaces, and it is
invariant to the rotation above. The functions here measure it:

    balance_*      how far the conserved quantity has actually moved
    overlap        agreement of the two leading eigenspaces
    energy_capture how much of the input-driven variance lives in the readout
    rel_commutator whether the two Grams commute, i.e. share an eigenbasis

They are computed in float64: the gap between a rank-10 and a rank-128 spectrum
spans many orders of magnitude and float32 loses the tail.
"""

from __future__ import annotations

import numpy as np
import torch

from .similarity import safe_corr, upper_triangular


def _np64(W) -> np.ndarray:
    if isinstance(W, torch.Tensor):
        W = W.detach().cpu().numpy()
    return np.asarray(W, dtype=np.float64)


def _eigh_desc(G):
    """Eigendecomposition of a symmetric matrix, largest eigenvalue first."""
    vals, vecs = np.linalg.eigh(0.5 * (G + G.T))
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def _row_cosine(X) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(n, 1e-12)
    return Xn @ Xn.T


def participation_ratio(vals) -> float:
    """``(sum v)^2 / sum v^2`` -- effective number of non-negligible values."""
    v = np.asarray(vals, dtype=np.float64)
    v = v[v > 0]
    if v.size == 0:
        return 0.0
    return float(v.sum() ** 2 / (v ** 2).sum())


def subspace_metrics(W_pre, W_post, k: int | None = None) -> dict:
    """Global alignment between the two Grams of one hidden population.

    Parameters
    ----------
    W_pre : [h, d_in]      incoming weights
    W_post : [d_out, h]    outgoing weights
    k : int, optional
        Subspace dimension. Defaults to ``min(d_out, h)``, which is the exact
        rank of ``G_out`` -- the outgoing Gram can never have more.

    Returns
    -------
    dict
        ``overlap``      ``||U_k^T V_k||_F^2 / k`` in [0, 1]; 1 when the two
                         leading eigenspaces coincide, ``k/h`` on average for
                         two independent random subspaces (``overlap_chance``).
        ``mean_principal_angle`` in degrees; 0 when they coincide.
        ``energy_capture`` fraction of ``tr(G_in)`` inside the readout
                         subspace; chance is again ``k/h``.
        ``rel_commutator`` ``||[G_in, G_out]||_F / (||G_in||_F ||G_out||_F)``;
                         exactly 0 when the two share an eigenbasis.
        ``balance_abs``  ``||G_in - G_out||_F``, the deep-linear conserved
                         quantity. Gradient flow holds this fixed at its value
                         at initialization.
        ``balance_rel``  the same, divided by the mean of the two Gram norms.
        ``spectrum_r``   correlation of the top-k log eigenvalues.
        ``pr_in``, ``pr_out`` participation ratio of each Gram's spectrum.
        ``r_full``       the ordinary neuron-wise directional alignment, for
                         comparison on the same checkpoint.
        ``r_topk_in``    the same after truncating ``W_pre`` to its own top-k
                         left-singular subspace.
        ``r_readout``    the same after projecting ``W_pre`` onto the readout
                         subspace. High ``r_readout`` with low ``r_full`` means
                         the alignment is confined to the task subspace and
                         masked by weight growth outside it.
    """
    W1 = _np64(W_pre)                     # [h, d_in]
    W2 = _np64(W_post)                    # [d_out, h]
    h = W1.shape[0]
    if W2.shape[1] != h:
        raise ValueError(f"hidden dimension mismatch: {W1.shape} vs {W2.shape}")
    k = int(k or min(W2.shape[0], h))
    k = max(1, min(k, h))

    G_in = W1 @ W1.T
    G_out = W2.T @ W2

    ev_in, U = _eigh_desc(G_in)
    ev_out, V = _eigh_desc(G_out)
    Uk, Vk = U[:, :k], V[:, :k]

    M = Uk.T @ Vk
    overlap = float((M ** 2).sum() / k)
    sv = np.clip(np.linalg.svd(M, compute_uv=False), 0.0, 1.0)
    mean_angle = float(np.degrees(np.arccos(sv)).mean())

    tr_in = float(np.trace(G_in))
    energy = float(np.trace(Vk.T @ G_in @ Vk) / tr_in) if tr_in > 0 else float("nan")

    C = G_in @ G_out - G_out @ G_in
    n_in, n_out = np.linalg.norm(G_in), np.linalg.norm(G_out)
    rel_comm = float(np.linalg.norm(C) / (n_in * n_out + 1e-300))

    balance_abs = float(np.linalg.norm(G_in - G_out))
    balance_rel = float(balance_abs / (0.5 * (n_in + n_out) + 1e-300))

    pos_in = np.maximum(ev_in[:k], 1e-300)
    pos_out = np.maximum(ev_out[:k], 1e-300)
    spectrum_r = safe_corr(np.log(pos_in), np.log(pos_out))

    # Neuron-wise alignment, full and restricted to two different subspaces.
    C_out = _row_cosine(W2.T)
    y = upper_triangular(C_out)
    r_full = safe_corr(upper_triangular(_row_cosine(W1)), y)
    W1_topk = Uk @ (Uk.T @ W1)
    r_topk_in = safe_corr(upper_triangular(_row_cosine(W1_topk)), y)
    W1_read = Vk @ (Vk.T @ W1)
    r_readout = safe_corr(upper_triangular(_row_cosine(W1_read)), y)

    return {
        "k": k, "h": h,
        "overlap": overlap, "overlap_chance": k / h,
        "mean_principal_angle": mean_angle,
        "energy_capture": energy, "energy_chance": k / h,
        "rel_commutator": rel_comm,
        "balance_abs": balance_abs, "balance_rel": balance_rel,
        "gram_norm_in": float(n_in), "gram_norm_out": float(n_out),
        "spectrum_r": spectrum_r,
        "pr_in": participation_ratio(ev_in), "pr_out": participation_ratio(ev_out),
        "r_full": r_full, "r_topk_in": r_topk_in, "r_readout": r_readout,
    }


def neuron_usage(W_pre, W_post) -> dict:
    """Per-neuron incoming and outgoing weight magnitude, and their product.

    A neuron with a tiny outgoing norm barely contributes to the function, but
    cosine similarity rescales every neuron to unit length, so such a neuron
    enters the alignment correlation with exactly the same weight as a heavily
    used one -- while its direction is close to whatever the initialization left
    there. When usage is very unequal, the neuron-wise score is dominated by
    neurons the network is not really using.
    """
    W1, W2 = _np64(W_pre), _np64(W_post)
    n_in = np.linalg.norm(W1, axis=1)
    n_out = np.linalg.norm(W2.T, axis=1)
    usage = n_in * n_out
    return {
        "n_in": n_in, "n_out": n_out, "usage": usage,
        "in_ratio": float(n_in.max() / max(n_in.min(), 1e-300)),
        "out_ratio": float(n_out.max() / max(n_out.min(), 1e-300)),
        "usage_pr": participation_ratio(usage),
        "usage_pr_frac": participation_ratio(usage) / len(usage),
    }
