"""Neuron-similarity forms and input-output alignment metrics.

This is the single source of truth for the project's central quantity. For a
hidden population ``h`` sitting between two weight matrices

    W_pre  : [h, d_in]     incoming weights
    W_post : [d_out, h]    outgoing weights

we build two ``[h, h]`` similarity matrices over the *same* neurons:

    G_in  = similarity(W_pre)          how similarly the neurons receive
    G_out = similarity(W_post.T)       how similarly the neurons send

and ask whether they agree.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

VALID_FORMS = ("quadratic", "cosine", "norm")


def _as_tensor(W) -> torch.Tensor:
    if not isinstance(W, torch.Tensor):
        W = torch.as_tensor(np.asarray(W), dtype=torch.float32)
    return W.detach().float().cpu()


@torch.no_grad()
def similarity(W, b=None, form: str = "cosine", orientation: str = "row") -> torch.Tensor:
    """Pairwise similarity between the rows (or columns) of ``W``.

    Parameters
    ----------
    W : tensor [out_features, in_features]
    b : tensor [out_features], optional
        Bias, only meaningful for ``orientation="row"``. It is appended to each
        row as the weight from a constant input -- the *extended* incoming
        vector ``[w_i; b_i]`` (``lib.alignment.extended``) -- and every form is
        then computed on the extended rows: ``quadratic`` is ``W W^T + b b^T``,
        ``cosine`` normalises the extended rows, ``norm`` uses their norms.
    form : {"quadratic", "cosine", "norm"}
    orientation : {"row", "col"}
        ``row`` compares output units by their incoming weights.
        ``col`` compares input units by their outgoing weights.

    Returns
    -------
    S : tensor, square, symmetric
    """
    W = _as_tensor(W)

    if orientation == "row":
        X = W
        if b is not None:
            X = torch.cat([W, _as_tensor(b).flatten().reshape(-1, 1)], dim=1)
    elif orientation == "col":
        X = W.T
    else:
        raise ValueError(f"orientation must be 'row' or 'col', got {orientation!r}")

    if form == "quadratic":
        S = X @ X.T
    elif form == "cosine":
        Xn = F.normalize(X, dim=1)
        S = Xn @ Xn.T
    elif form == "norm":
        # WARNING: this form is exactly rank 1. ``outer(n, n)`` encodes only each
        # neuron's weight *magnitude* and nothing about its direction, so an
        # alignment score computed from it reduces to correlating n_i n_j
        # against m_i m_j -- a magnitude statistic that says nothing about which
        # neurons share inputs. It is not a peer of the other two forms, and the
        # conclusions it gives can disagree with them completely. Use it only
        # as a diagnostic for magnitude coupling.
        norms = torch.linalg.norm(X, dim=1)
        S = torch.outer(norms, norms)
    else:
        raise ValueError(f"Unknown form {form!r}; choose from {VALID_FORMS}")

    return 0.5 * (S + S.T)


def hidden_io_similarity(W_pre, W_post, form: str = "cosine", b_pre=None):
    """The two ``[h, h]`` similarity matrices of one hidden population.

    Returns ``(G_in, G_out)`` where ``G_in`` compares incoming weight vectors
    and ``G_out`` compares outgoing weight vectors of the same neurons.
    """
    G_in = similarity(W_pre, b=b_pre, form=form, orientation="row")
    G_out = similarity(W_post, form=form, orientation="col")
    if G_in.shape != G_out.shape:
        raise ValueError(
            "W_pre and W_post do not share a hidden dimension: "
            f"G_in {tuple(G_in.shape)} vs G_out {tuple(G_out.shape)}"
        )
    return G_in, G_out


def upper_triangular(M) -> np.ndarray:
    """Strict upper-triangular entries -- each unordered pair counted once."""
    M = M.detach().cpu().numpy() if isinstance(M, torch.Tensor) else np.asarray(M)
    return M[np.triu_indices(M.shape[0], k=1)]


def safe_corr(x, y, method: str = "pearson") -> float:
    """Correlation that returns NaN instead of raising on a constant input."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    r = pearsonr(x, y)[0] if method == "pearson" else spearmanr(x, y)[0]
    return float(r)


#: The three forms are not independent. The Gram factors exactly as
#: ``(W W^T)_ij = ||w_i|| ||w_j|| cos(w_i, w_j)``, so ``quadratic = norm (*)
#: cosine`` elementwise: ``direction`` and ``magnitude`` are the two factors,
#: ``combined`` their product. ``magnitude`` is ``outer(n, n)``, exactly rank 1:
#: it carries one number per neuron and nothing pairwise, so magnitude
#: alignment can be high while direction alignment is zero.
COMPONENTS = {"direction": "cosine", "magnitude": "norm", "combined": "quadratic"}


@torch.no_grad()
def alignment_pearson(W_pre, W_post, form: str = "cosine", b_pre=None) -> float:
    """Just the alignment correlation, without the commutator.

    :func:`alignment_metrics` also forms ``G_in G_out - G_out G_in``, which is
    two dense ``h x h`` products. That is negligible at h = 128 and dominates
    everything else by h = 2048, where a trajectory over every checkpoint of
    every seed would otherwise cost more than the training did.
    """
    G_in, G_out = hidden_io_similarity(W_pre, W_post, form=form, b_pre=b_pre)
    return safe_corr(upper_triangular(G_in), upper_triangular(G_out))


@torch.no_grad()
def alignment_metrics(W_pre, W_post, form: str = "cosine", b_pre=None) -> dict:
    """Alignment between the incoming and outgoing similarity of one layer.

    Returns
    -------
    dict with
        pearson, spearman : agreement of the two similarity structures
        comm_norm, relative_comm_norm : ``||G_in G_out - G_out G_in||``, zero
            when the two matrices share an eigenbasis
        mean_abs_in, mean_abs_out : magnitude of each similarity structure,
            needed to tell a real change from a rescaling
    """
    G_in, G_out = hidden_io_similarity(W_pre, W_post, form=form, b_pre=b_pre)

    # Each unordered pair once: the off-diagonal duplicates every pair, which
    # does not change Pearson r but doubles the cost and fakes the sample size
    # of the p-value.
    x = upper_triangular(G_in)
    y = upper_triangular(G_out)

    comm = G_in @ G_out - G_out @ G_in
    comm_norm = torch.linalg.norm(comm)
    n_in = torch.linalg.norm(G_in)
    n_out = torch.linalg.norm(G_out)

    return {
        "pearson": safe_corr(x, y, "pearson"),
        "spearman": safe_corr(x, y, "spearman"),
        "comm_norm": float(comm_norm),
        "relative_comm_norm": float(comm_norm / (n_in * n_out + 1e-12)),
        "mean_abs_in": float(np.mean(np.abs(x))),
        "mean_abs_out": float(np.mean(np.abs(y))),
        "n_hidden": int(G_in.shape[0]),
    }
