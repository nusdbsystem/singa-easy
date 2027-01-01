"""Uncertainty of a prediction: dropout stays active and the network answers the same input several times.

Method: Gal and Ghahramani, "Dropout as a Bayesian Approximation", ICML 2016.
"""
import torch
import torch.nn as nn
from torch.nn import functional as F


class MCDropout(nn.Dropout):
    """Dropout that is also active in evaluation mode."""

    def forward(self, x):
        return F.dropout(x, self.p, training=True, inplace=self.inplace)


def enable_mc_dropout(model):
    """Replace every dropout layer of the model by `MCDropout`."""
    for name, layer in model.named_children():
        if isinstance(layer, nn.Dropout):
            setattr(model, name, MCDropout(layer.p, layer.inplace))
        else:
            enable_mc_dropout(layer)
    return model


@torch.no_grad()
def predict_with_uncertainty(predict, x, trials=10):
    """Mean and standard deviation of `predict(x)` over several trials."""
    outputs = torch.stack([predict(x) for _ in range(trials)])
    return outputs.mean(0), outputs.std(0, unbiased=False)
