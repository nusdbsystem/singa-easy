"""Sliced networks: a sub-model is the same as a smaller network with the first channels of the large one."""
import copy
import unittest

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v2, resnet18

from src.networks import RATES, build
from src.slicing import SlicedLinear, make_sliceable, sample_rates, set_rate, sliced_backward


def plain_network(width):
    return nn.Sequential(nn.Conv2d(3, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(), nn.Conv2d(width, width, 3),
                         nn.BatchNorm2d(width), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, 5))


class Slicing(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_sub_model_is_a_smaller_network(self):
        large, x = make_sliceable(plain_network(32), RATES, groups=8), torch.randn(4, 3, 16, 16)
        for index, rate in enumerate(RATES):
            small = make_sliceable(plain_network(int(32 * rate)), [1.0], groups=int(8 * rate))
            for p, q in zip(small.parameters(), large.parameters()):
                p.data.copy_(q.data[tuple(slice(size) for size in p.shape)])
            set_rate(large, index)
            torch.testing.assert_close(large(x), small(x))

    def test_unused_channels_get_no_gradient(self):
        model = make_sliceable(plain_network(32), RATES)
        set_rate(model, 2)
        model(torch.randn(2, 3, 16, 16)).sum().backward()
        self.assertGreater(model[3].weight.grad[:16, :16].abs().sum(), 0)
        self.assertEqual(model[3].weight.grad[16:].abs().sum() + model[3].weight.grad[:, 16:].abs().sum(), 0)

    def test_keep_weights(self):
        network = resnet18(num_classes=5)
        sliced = make_sliceable(copy.deepcopy(network), RATES, keep_weights=True)
        torch.testing.assert_close(sliced.layer4[1].conv2.weight, network.layer4[1].conv2.weight)
        self.assertIsInstance(sliced.fc, SlicedLinear)

    def test_other_networks(self):
        """Depthwise convolutions, group and batch normalisation, and both networks of the experiments."""
        networks = [(make_sliceable(mobilenet_v2(num_classes=2), RATES, groups), 64) for groups in (8, 0)]
        networks += [(build("cifar10"), 32), (build("xray"), 64)]
        for model, size in networks:
            for index in range(len(RATES)):
                set_rate(model, index)
                self.assertEqual(model(torch.randn(2, 3, size, size)).shape[0], 2)

    def test_training_step(self):
        """The gradient is the sum over the largest, the smallest and one sub-model in between."""
        self.assertEqual(sample_rates(3, np.random.default_rng(0)), [0, 1, 2])
        model, x, y = make_sliceable(plain_network(32), RATES), torch.randn(4, 3, 16, 16), torch.tensor([0, 1, 2, 3])
        chosen = sample_rates(4, np.random.default_rng(1))
        sliced_backward(model, x, y, F.cross_entropy, 4, np.random.default_rng(1))
        together = model[0].weight.grad.clone()
        model.zero_grad()
        for index in chosen:
            set_rate(model, index)
            F.cross_entropy(model(x), y).backward()
        torch.testing.assert_close(together, model[0].weight.grad)


if __name__ == "__main__":
    unittest.main()
