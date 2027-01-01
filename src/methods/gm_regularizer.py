"""Adaptive regularisation with a Gaussian mixture prior.

Every weight matrix gets its own zero-mean Gaussian mixture. An EM algorithm fits the mixture to the weights during
training, and the gradient of its negative logarithm is added to the gradient of the loss. So the strength of the
regularisation follows the weights, unlike with one fixed weight decay.

Method: Luo et al., "Adaptive Lightweight Regularization Tool for Complex Analytics", ICDE 2018.
"""
import math

import torch


class _Mixture:
    """Gaussian mixture of one weight tensor: mixing weights `pi` and precisions (1 / variance) `precision`."""

    def __init__(self, name, weight, a, b, alpha, components, ratio):
        size = weight.numel()
        self.alpha = size**alpha
        self.b = b * size
        self.a = 1 + self.b * a
        # starting value from the number of connections of the layer
        if "conv" in name or "downsample" in name:
            base = weight.shape[0] * weight.shape[2] * weight.shape[3] / 20
        else:
            base = 3 * weight.shape[1] / 10
        exponents = torch.arange(components, dtype=torch.float64, device=weight.device)
        self.precision = base * (1 + ratio)**exponents
        self.pi = torch.full_like(self.precision, 1 / components)
        self.gradient = None

    def e_step(self, w):
        """Responsibility of every component for every weight; w has the shape [size, 1]."""
        density = torch.sqrt(self.precision / (2 * math.pi)) * torch.exp(-0.5 * self.precision * w**2) * self.pi
        self.responsibility = density / density.sum(1, keepdim=True)

    def m_step(self, w):
        total = self.responsibility.sum(0)
        self.precision = (2 * (self.a - 1) + total) / (2 * self.b + (self.responsibility * w**2).sum(0))
        self.pi = (total + self.alpha - 1) / (len(w) + len(self.pi) * (self.alpha - 1))

    def update_gradient(self, w):
        self.gradient = (self.responsibility * self.precision).sum(1, keepdim=True) * w


class GMRegularizer:
    """Call `add_gradients` between `loss.backward()` and `optimizer.step()`.

    a, b, alpha      parameters of the priors of the mixture
    components       Gaussians per weight matrix
    ratio            the starting precisions grow by the factor 1 + ratio from one component to the next
    mixture_every    steps between two updates of the mixture (every step in the first epoch)
    gradient_every   steps between two updates of the added gradient (every step in the first epoch)
    """

    def __init__(self, model, a=0.001, b=0.0001, alpha=0.5, components=4, ratio=0.0001, mixture_every=100,
                 gradient_every=50):
        self.model, self.mixture_every, self.gradient_every = model, mixture_every, gradient_every
        self.mixtures = {name: _Mixture(name, p, a, b, alpha, components, ratio)
                         for name, p in model.named_parameters() if p.ndim >= 2}

    @torch.no_grad()
    def add_gradients(self, epoch, step, classes, train_size, weight_decay=0.0):
        """epoch counts from 1, step from 0. Biases and normalisation layers get the usual weight decay."""
        update_gradient = epoch < 2 or step % self.gradient_every == 0
        update_mixture = epoch < 2 or step % self.mixture_every == 0
        for name, p in self.model.named_parameters():
            if p.grad is None:
                continue
            if name not in self.mixtures:
                p.grad.add_(p, alpha=weight_decay)
                continue
            mixture, w = self.mixtures[name], p.double().reshape(-1, 1)
            if update_gradient or update_mixture:
                mixture.e_step(w)
            if update_gradient:
                mixture.update_gradient(w)
            p.grad.add_(mixture.gradient.reshape(p.shape).to(p.dtype) / (classes * train_size))
            if update_mixture:
                mixture.m_step(w)
