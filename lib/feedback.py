"""Feedback alignment: a network whose backward pass does not use ``W.T``.

This is the falsifier for the coupling the report proposes. Backpropagation
sends the error into a hidden layer through the *transpose of that layer's own
outgoing weights*:

    delta_h = W_post.T delta_out

so neuron i's incoming update is steered by row i of ``W_post.T``, which is its
own outgoing weight vector ``v_i``. Two neurons with similar outgoing vectors
therefore receive the same error signal and their incoming weights are driven to
the same place -- which is exactly why ``G_in`` comes to track ``G_out``.

Feedback alignment (Lillicrap et al. 2016) replaces ``W_post.T`` with a *fixed
random* matrix ``B``. The network still learns, but the quantity steering the
incoming updates is no longer the outgoing weights, so the coupling the report
names is removed at the source. What the incoming similarity should now track is
``B B.T`` rather than ``W_post.T W_post``.

The forward pass is untouched, so this is not a different architecture: it is the
same network trained by a rule in which the backward projection and the forward
projection are two different objects rather than one object read twice.
"""

from __future__ import annotations

import math

import torch

from .models import MLP


class _FeedbackAlignedLinear(torch.autograd.Function):
    """``y = x W.T + b`` forward; ``B`` in place of ``W`` on the way back.

    Only ``grad_x`` changes. The weight and bias gradients are the ordinary
    outer products, so each layer still performs correct local gradient descent
    on the error signal it is handed -- what changes is which error signal
    arrives.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, feedback):
        ctx.save_for_backward(x, feedback)
        return x.mm(weight.t()) + bias

    @staticmethod
    def backward(ctx, grad_out):
        x, feedback = ctx.saved_tensors
        grad_x = grad_out.mm(feedback)          # backprop would use `weight`
        grad_w = grad_out.t().mm(x)
        grad_b = grad_out.sum(0)
        return grad_x, grad_w, grad_b, None


class FeedbackMLP(MLP):
    """:class:`~lib.models.MLP` whose backward pass uses fixed random matrices.

    The state-dict keys of the weights are unchanged (``layers.i.weight``), so
    every analysis in the project reads a feedback-aligned run exactly as it
    reads an ordinary one. The feedback matrices are registered as buffers, so
    they travel with the checkpoint and the analysis can ask what the incoming
    weights were actually being steered towards.

    Layer 0's incoming gradient is discarded (nothing precedes it), so only
    layers 1 and up are given a feedback matrix.
    """

    def __init__(self, *args, feedback_seed: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.feedback_seed = feedback_seed
        gen = torch.Generator().manual_seed(feedback_seed + 90_001)
        for i, layer in enumerate(self.layers):
            if i == 0:
                continue
            # Same distribution nn.Linear uses for its own weights, so B is not
            # systematically larger or smaller than the W.T it replaces.
            bound = 1.0 / math.sqrt(layer.in_features)
            B = torch.empty(layer.out_features, layer.in_features)
            B.uniform_(-bound, bound, generator=gen)
            self.register_buffer(f"feedback_{i}", B)

    def forward(self, x):
        x = self.flatten(x)
        for i, layer in enumerate(self.layers):
            if i == 0:
                x = layer(x)
            else:
                x = _FeedbackAlignedLinear.apply(
                    x, layer.weight, layer.bias, getattr(self, f"feedback_{i}")
                )
            if i < len(self.layers) - 1:
                x = self.activation(x)
        return x


def feedback_angle(W_post, B) -> float:
    """Degrees between the forward matrix and the feedback matrix it replaces.

    The standard feedback-alignment diagnostic: 90 degrees is no relationship,
    and a fall below 90 is the forward weights rotating to meet the fixed random
    backward ones. Computed on the flattened matrices, which is the same as the
    Frobenius-inner-product angle.
    """
    a = torch.as_tensor(W_post, dtype=torch.float64).detach().flatten()
    b = torch.as_tensor(B, dtype=torch.float64).detach().flatten()
    cos = torch.dot(a, b) / (a.norm() * b.norm() + 1e-30)
    return float(torch.rad2deg(torch.arccos(cos.clamp(-1.0, 1.0))))
