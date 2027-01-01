"""Model slicing: one set of weights that holds several sub-models.

At slice rate r, every layer uses only the first r-part of its channels, so a sub-model needs neither extra
weights nor loading. `make_sliceable` converts any PyTorch network, `set_rate` switches between the sub-models.

Method: Cai et al., "Model Slicing for Supporting Complex Analytics with Elastic Inference Cost and Resource
Constraints", VLDB 2020.
"""
import torch.nn as nn
from torch.nn import functional as F


class SlicedConv2d(nn.Conv2d):
    def __init__(self, *args, rates, **kwargs):
        super().__init__(*args, **kwargs)
        self.rate_index, self.rates_in, self.rates_out = 0, list(rates), list(rates)

    def forward(self, x):
        channels_in = round(self.in_channels * self.rates_in[self.rate_index])
        channels_out = round(self.out_channels * self.rates_out[self.rate_index])
        groups = round(self.groups * self.rates_in[self.rate_index]) if self.groups > 1 else 1
        weight = self.weight[:channels_out, :channels_in]
        bias = None if self.bias is None else self.bias[:channels_out]
        return F.conv2d(x, weight, bias, self.stride, self.padding, self.dilation, groups)


class SlicedLinear(nn.Linear):
    def __init__(self, *args, rates, **kwargs):
        super().__init__(*args, **kwargs)
        self.rate_index, self.rates_in, self.rates_out = 0, list(rates), list(rates)

    def forward(self, x):
        features_in = round(self.in_features * self.rates_in[self.rate_index])
        features_out = round(self.out_features * self.rates_out[self.rate_index])
        bias = None if self.bias is None else self.bias[:features_out]
        return F.linear(x, self.weight[:features_out, :features_in], bias)


class SlicedGroupNorm(nn.GroupNorm):
    """Replaces batch normalisation: its statistics do not depend on the slice rate."""

    def __init__(self, *args, rates, **kwargs):
        super().__init__(*args, **kwargs)
        self.rate_index, self.rates_in = 0, list(rates)

    def forward(self, x):
        channels = int(self.num_channels * self.rates_in[self.rate_index])
        groups = round(channels * self.num_groups / self.num_channels)
        return F.group_norm(x, groups, self.weight[:channels], self.bias[:channels], self.eps)


class SlicedBatchNorm2d(nn.Module):
    """The alternative to group normalisation: one batch normalisation layer for every slice rate."""

    def __init__(self, channels, rates):
        super().__init__()
        self.rate_index, self.rates_in = 0, list(rates)
        self.layers = nn.ModuleList(nn.BatchNorm2d(int(channels * rate)) for rate in rates)

    def forward(self, x):
        return self.layers[self.rate_index](x)


SLICED_LAYERS = (SlicedConv2d, SlicedLinear, SlicedGroupNorm, SlicedBatchNorm2d)


def _sliced_copy(layer, rates, groups):
    """The sliceable counterpart of one layer, or None if the layer has no weights to slice."""
    if isinstance(layer, nn.Conv2d):
        return SlicedConv2d(layer.in_channels, layer.out_channels, layer.kernel_size, layer.stride, layer.padding,
                            layer.dilation, layer.groups, layer.bias is not None, rates=rates)
    if isinstance(layer, nn.Linear):
        return SlicedLinear(layer.in_features, layer.out_features, layer.bias is not None, rates=rates)
    if isinstance(layer, nn.BatchNorm2d):
        if groups == 0:
            return SlicedBatchNorm2d(layer.num_features, rates)
        return SlicedGroupNorm(groups, layer.num_features, layer.eps, rates=rates)
    return None


def make_sliceable(model, rates, groups=8, keep_weights=False):
    """Replace every convolution, linear and batch normalisation layer of `model` by a sliceable one.

    rates         slice rates in descending order, starting with 1, e.g. [1.0, 0.75, 0.5, 0.25]
    groups        groups of the group normalisation; 0 uses one batch normalisation per slice rate instead
    keep_weights  keep the weights of `model` (e.g. from ImageNet); otherwise the new layers are initialised again
    """
    rates = list(rates)
    if rates[0] != 1 or rates != sorted(set(rates), reverse=True):
        raise ValueError(f"slice rates must start with 1 and descend: {rates}")
    if keep_weights and groups == 0:
        raise ValueError("keep_weights needs group normalisation (groups > 0)")

    def convert(parent):
        for name, layer in parent.named_children():
            sliced = _sliced_copy(layer, rates, groups)
            if sliced is None:
                convert(layer)
                continue
            if keep_weights:
                sliced.load_state_dict({k: v for k, v in layer.state_dict().items() if k in ("weight", "bias")})
            setattr(parent, name, sliced)

    convert(model)
    layers = [m for m in model.modules() if isinstance(m, SLICED_LAYERS)]
    layers[0].rates_in = [1.0] * len(rates)      # the input image and the class scores keep their full size
    layers[-1].rates_out = [1.0] * len(rates)
    return model


def set_rate(model, index):
    """Switch the whole model to sub-model `index`; 0 is the full model."""
    for layer in model.modules():
        if isinstance(layer, SLICED_LAYERS):
            layer.rate_index = index


def sample_rates(n_rates, rng):
    """Sub-models for one training step: the largest, the smallest and a random one in between."""
    if n_rates <= 2:
        return list(range(n_rates))
    return [0, int(rng.integers(1, n_rates - 1)), n_rates - 1]


def sliced_backward(model, x, y, loss_function, n_rates, rng):
    """Forward and backward pass of one training step. The gradients of the sampled sub-models are added up.

    Returns the loss of every sampled sub-model. The caller runs the optimiser.
    """
    losses = []
    for index in sample_rates(n_rates, rng):
        set_rate(model, index)
        loss = loss_function(model(x), y)
        loss.backward()
        losses.append(loss.detach())
    return losses
