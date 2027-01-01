"""Networks of the experiments: ResNet-50 for 224 x 224 images (X-ray) and for 32 x 32 images (CIFAR-10)."""
import torch
import torch.nn as nn
import torchvision

from .data import DATA_DIR
from .slicing import make_sliceable

RATES = [1.0, 0.75, 0.5, 0.25]
IMAGENET_WEIGHTS = DATA_DIR / "resnet50/resnet50-0676ba61.pth"


class PreactBottleneck(nn.Module):
    """Bottleneck block with normalisation and ReLU before every convolution."""
    expansion = 4

    def __init__(self, channels_in, channels, stride=1, shortcut=False):
        super().__init__()
        channels_out = channels * self.expansion
        self.bn1 = nn.BatchNorm2d(channels_in)
        self.conv1 = nn.Conv2d(channels_in, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, channels_out, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if shortcut:
            self.downsample = nn.Sequential(nn.Conv2d(channels_in, channels_out, 1, stride, bias=False),
                                            nn.BatchNorm2d(channels_out))

    def forward(self, x):
        out = self.relu(self.bn1(x))
        residual = x if self.downsample is None else self.downsample(out)
        out = self.conv1(out)
        out = self.conv2(self.relu(self.bn2(out)))
        out = self.conv3(self.relu(self.bn3(out)))
        return out + residual


class CifarResNet(nn.Module):
    """ResNet for 32 x 32 images: three stages with 16, 32 and 64 base channels."""

    def __init__(self, depth=50, classes=10):
        super().__init__()
        blocks = (depth - 2) // 9
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.layer1 = self._stage(16, 16, blocks, stride=1)
        self.layer2 = self._stage(64, 32, blocks, stride=2)
        self.layer3 = self._stage(128, 64, blocks, stride=2)
        self.bn1 = nn.BatchNorm2d(256)
        self.relu = nn.ReLU(inplace=True)
        self.avgpool = nn.AvgPool2d(8)
        self.fc = nn.Linear(256, classes)

    @staticmethod
    def _stage(channels_in, channels, blocks, stride):
        first = PreactBottleneck(channels_in, channels, stride, shortcut=True)
        rest = [PreactBottleneck(4 * channels, channels) for _ in range(1, blocks)]
        return nn.Sequential(first, *rest)

    def forward(self, x):
        x = self.layer3(self.layer2(self.layer1(self.conv1(x))))
        x = self.avgpool(self.relu(self.bn1(x)))
        return self.fc(x.flatten(1))


def build(dataset, rates=RATES, groups=8, pretrained=False):
    """The sliceable network for a dataset; pretrained=True starts from ImageNet weights (X-ray only)."""
    if dataset == "cifar10":
        if pretrained:
            raise ValueError("there are no ImageNet weights for the CIFAR-10 network")
        network = CifarResNet(50, 10)
    elif dataset == "xray":
        network = torchvision.models.resnet50(weights=None)
        if pretrained:
            network.load_state_dict(torch.load(IMAGENET_WEIGHTS, map_location="cpu", weights_only=True))
        network.fc = nn.Sequential(nn.Linear(network.fc.in_features, 2), nn.LogSoftmax(dim=1))
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    return make_sliceable(network, rates, groups, keep_weights=pretrained)


def load_run(run, checkpoint="last", device="cpu"):
    """Load a trained network from the folder written by `src.train`: (network, checkpoint content)."""
    state = torch.load(run / f"{checkpoint}.pt", map_location="cpu", weights_only=True)
    network = build(state["config"]["dataset"], state["config"]["rates"])
    network.load_state_dict(state["model"])
    return network.to(device).eval(), state
