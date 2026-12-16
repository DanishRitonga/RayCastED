# Ported from Ultralytics (AGPL-3.0). See LICENSE.ultralytics in model/blocks/_vendor.
# ruff: noqa: N803, N806
"""MuSGD: hybrid Muon + SGD optimizer."""

from __future__ import annotations

import torch
from torch import optim


def zeropower_via_newtonschulz5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Approximate orthogonalization of a 2D matrix with Newton-Schulz iterations."""
    assert len(G.shape) == 2
    X = G.bfloat16()
    X /= X.norm() + eps
    if G.size(0) > G.size(1):
        X = X.T
    for a, b, c in [
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
    ]:
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X


def muon_update(grad: torch.Tensor, momentum: torch.Tensor, beta: float = 0.95, nesterov: bool = True) -> torch.Tensor:
    """Compute a Muon update with momentum and orthogonalization."""
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp(momentum, beta) if nesterov else momentum
    if update.ndim == 4:
        update = update.view(len(update), -1)
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, grad.size(-2) / grad.size(-1)) ** 0.5
    return update


class MuSGD(optim.Optimizer):
    """Hybrid optimizer combining Muon and SGD updates."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        use_muon: bool = False,
        muon: float = 0.5,
        sgd: float = 0.5,
    ):
        """Initialize MuSGD optimizer."""
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov, use_muon=use_muon)
        super().__init__(params, defaults)
        self.muon = muon
        self.sgd = sgd

    @torch.no_grad()
    def step(self, closure=None):
        """Apply one optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group['use_muon']:
                for p in group['params']:
                    lr = group['lr']
                    if p.grad is None:
                        continue
                    grad = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state['momentum_buffer'] = torch.zeros_like(p)
                        state['momentum_buffer_SGD'] = torch.zeros_like(p)
                    update = muon_update(
                        grad, state['momentum_buffer'], beta=group['momentum'], nesterov=group['nesterov']
                    )
                    p.add_(update.reshape(p.shape), alpha=-(lr * self.muon))
                    if group['weight_decay'] != 0:
                        grad = grad.add(p, alpha=group['weight_decay'])
                    state['momentum_buffer_SGD'].mul_(group['momentum']).add_(grad)
                    sgd_update = (
                        grad.add(state['momentum_buffer_SGD'], alpha=group['momentum'])
                        if group['nesterov']
                        else state['momentum_buffer_SGD']
                    )
                    p.add_(sgd_update, alpha=-(lr * self.sgd))
            else:
                for p in group['params']:
                    lr = group['lr']
                    if p.grad is None:
                        continue
                    grad = p.grad
                    if group['weight_decay'] != 0:
                        grad = grad.add(p, alpha=group['weight_decay'])
                    state = self.state[p]
                    if len(state) == 0:
                        state['momentum_buffer'] = torch.zeros_like(p)
                    state['momentum_buffer'].mul_(group['momentum']).add_(grad)
                    update = (
                        grad.add(state['momentum_buffer'], alpha=group['momentum'])
                        if group['nesterov']
                        else state['momentum_buffer']
                    )
                    p.add_(update, alpha=-lr)
        return loss
