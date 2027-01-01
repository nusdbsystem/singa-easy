"""Grad-CAM: a heat map of the image regions that raise the score of a class.

Method: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", ICCV 2017.
"""
import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image
from torch.nn import functional as F


def last_feature_layer(model):
    """The last convolutional stage of the networks in torchvision."""
    for name in ("layer4", "features", "layer3"):          # ResNet; VGG, DenseNet, AlexNet; CIFAR ResNet
        if hasattr(model, name):
            return getattr(model, name)
    raise ValueError("unknown network: pass the layer")


def gradcam(model, x, target=None, layer=None):
    """Heat maps in [0, 1] for a batch of images [n, 3, h, w]; result [n, h, w].

    target   class to explain, by default the predicted one
    layer    module whose output is explained, by default the last convolutional stage
    """
    kept = {}

    def keep(_module, _inputs, output):
        output.retain_grad()
        kept["features"] = output
        return output.clone()                               # an in-place ReLU may follow

    hook = (layer or last_feature_layer(model)).register_forward_hook(keep)
    try:
        with torch.enable_grad():
            scores = model(x.detach().requires_grad_(True))
            classes = scores.argmax(1) if target is None else torch.full((len(x),), target, device=x.device)
            model.zero_grad(set_to_none=True)
            scores.gather(1, classes[:, None]).sum().backward()
    finally:
        hook.remove()
    weights = kept["features"].grad.mean((2, 3), keepdim=True)
    activations = kept["features"].detach().relu()          # DenseNet applies this ReLU after its last stage
    heat = (weights * activations).sum(1, keepdim=True).relu()
    model.zero_grad(set_to_none=True)

    low, high = heat.amin((2, 3), keepdim=True), heat.amax((2, 3), keepdim=True)
    heat = (heat - low) / (high - low).clamp_min(1e-12)
    return F.interpolate(heat, x.shape[2:], mode="bilinear", align_corners=False)[:, 0].cpu().numpy()


def heat_layer(heat, colormap="jet"):
    """A heat map in [0, 1] as a transparent RGBA image, to lay over the picture; cold regions stay clear."""
    colors = colormaps[colormap](np.clip(heat, 0, 1))
    colors[..., 3] = 0.65 * np.clip(1.6 * heat, 0, 1)
    return np.uint8(255 * colors)


def overlay(image, layer):
    """Lay an RGBA array from `heat_layer` or `lime.outline` over a PIL image."""
    layer = Image.fromarray(layer).resize(image.size, Image.Resampling.BILINEAR)
    return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")
