"""Occlusion map: a square slides over the image; where it lowers the probability of the class, the image matters."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def occlusion_map(model, x, labels, size=64, stride=32, fill=0.0):
    """Importance maps [n, h, w] for a batch of images [n, 3, h, w]. `fill` is the value inside the square.

    The importance is 1 - p / max p, where p is the probability with the square at this position.
    """
    n, _, height, width = x.shape
    rows, columns = (height - size) // stride + 1, (width - size) // stride + 1
    probability = torch.empty(n, rows, columns, device=x.device)
    for i in range(rows):
        for j in range(columns):
            covered = x.clone()
            covered[:, :, i * stride:i * stride + size, j * stride:j * stride + size] = fill
            probability[:, i, j] = model(covered).sigmoid().gather(1, labels[:, None])[:, 0]
    importance = 1 - probability / probability.amax((1, 2), keepdim=True)
    return F.interpolate(importance[:, None], (height, width), mode="bicubic", align_corners=False)[:, 0].cpu().numpy()
