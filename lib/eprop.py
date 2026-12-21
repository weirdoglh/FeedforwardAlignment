"""Random e-prop: a three-factor rule with the error broadcast straight to each layer.

Feedback alignment (:mod:`lib.feedback`) keeps backprop's chain: the error still
walks back one layer at a time, only through ``B`` instead of ``W.T``. Random
e-prop (Bellec et al. 2020) removes the chain as well. Every hidden population
receives the output error directly, through its own fixed random projection,
as a neuron-specific modulatory signal::

    L_l = B_l e                       e = softmax(z) - y*      (learning signal)
    dW_l[j, i] = -eta L_l[j] E_l[j, i]                         (three factors)

and each synapse supplies only a local eligibility trace ``E``. In a static
feedforward network the trace settles within a sample, so it is the
coincidence of a presynaptic and a postsynaptic term -- Bellec's, the local
derivative of the activation (a pseudo-derivative for a spiking unit, the
exact one here)::

    deriv   E[j, i] = phi'(a_j) h_i

For ReLU, ``phi'(a_j)`` is whether neuron j is above threshold: a postsynaptic
gate. The rule is exactly direct feedback alignment (Nokland 2016).

The output layer has its error locally and learns by the delta rule,
``dW_out = -eta e h.T``, which is the same three-factor form with ``L = e``.

What this asks of the report's mechanism: the backward matrix for population l
is ``B_l``, of shape ``[d_out, h_l]``, while its outgoing matrix ``W_post`` is
``[h_{l+1}, h_l]``. For the last hidden population the two have the same shape
and the setup is feedback alignment again. For the first they are different
objects altogether: nothing in the rule ever asks ``W_post`` to turn towards
``B_l``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .models import MLP

ELIGIBILITIES = ("deriv",)


class EpropMLP(MLP):
    """:class:`~lib.models.MLP` trained by random e-prop.

    The forward pass is the parent's. There is no backward pass: after the
    forward, :meth:`assign_grads` writes the rule's update into every
    parameter's ``.grad``, so the optimizer steps it exactly as it steps a
    gradient and the comparison with the other rules holds the optimizer fixed.

    The feedback matrices are buffers named ``feedback_<pop>`` and stored as
    ``[d_out, h_pop]`` -- the orientation of a ``W_post`` -- which is the
    convention :class:`~lib.feedback.FeedbackMLP` uses, so the analyses read a
    population's backward matrix from either kind of run by the same key.
    """

    def __init__(self, *args, eligibility: str = "deriv", feedback_seed: int = 0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        if eligibility not in ELIGIBILITIES:
            raise ValueError(f"eligibility must be one of {ELIGIBILITIES}, "
                             f"got {eligibility!r}")
        self.eligibility = eligibility
        self.feedback_seed = feedback_seed
        gen = torch.Generator().manual_seed(feedback_seed + 90_101)
        for pop, h in enumerate(self.hidden_sizes, start=1):
            # The bound nn.Linear would give the last layer's weights, so the
            # last population's B is drawn like the W_post it stands in for.
            # Under Adam the scale of B is immaterial.
            bound = 1.0 / math.sqrt(h)
            B = torch.empty(self.output_dim, h)
            B.uniform_(-bound, bound, generator=gen)
            self.register_buffer(f"feedback_{pop}", B)
        self._cache = None

    def forward(self, x):
        x = self.flatten(x)
        # What each layer received and, for the hidden ones, its drive: the two
        # local quantities the eligibility trace is built from.
        pre, drive = [x], []
        for layer in self.layers[:-1]:
            a = layer(x)
            x = self.activation(a)
            drive.append(a)
            pre.append(x)
        self._cache = ([t.detach() for t in pre], [t.detach() for t in drive])
        return self.layers[-1](x)

    def _post_factor(self, a, h):
        """The postsynaptic half of the eligibility trace, one per neuron."""
        # phi'(a) for whichever activation the model has, taken elementwise by
        # autograd rather than written out once per activation.
        with torch.enable_grad():
            a = a.detach().requires_grad_(True)
            (d,) = torch.autograd.grad(self.activation(a).sum(), a)
        return d

    @torch.no_grad()
    def assign_grads(self, output, target):
        """Write the rule's update into ``.grad`` for the forward just run.

        Scaled like the gradient of the batch-mean cross-entropy, so the same
        learning rate means the same step size it does under the other rules.
        """
        pre, drive = self._cache
        n = target.size(0)
        e = (F.softmax(output, dim=1) - F.one_hot(target, self.output_dim)) / n

        out = self.layers[-1]
        out.weight.grad = e.t().mm(pre[-1])
        out.bias.grad = e.sum(0)

        for pop, layer in enumerate(self.layers[:-1], start=1):
            signal = e.mm(getattr(self, f"feedback_{pop}"))          # [n, h]
            delta = signal * self._post_factor(drive[pop - 1], pre[pop])
            layer.weight.grad = delta.t().mm(pre[pop - 1])
            layer.bias.grad = delta.sum(0)
