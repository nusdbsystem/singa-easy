"""ImageClassifier with all methods switched on, and the explanations, on a small artificial dataset."""
import unittest

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.models import densenet121, resnet18, vgg11_bn

from src.classifier import ImageClassifier
from src.explain import gradcam, heat_layer, occlusion_map, overlay
from src.methods import GMRegularizer, LabelDriftAdapter, SelfPacedDataset


class Squares(Dataset):
    """Noise with a bright square: at the top left for class 0, at the bottom right for class 1."""

    def __init__(self, n=48, seed=0):
        self.x = 0.3 * torch.randn(n, 3, 32, 32, generator=torch.Generator().manual_seed(seed))
        self.y = torch.arange(n) % 2
        self.x[self.y == 0, :, 2:14, 2:14] += 2
        self.x[self.y == 1, :, 18:30, 18:30] += 2

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


class Classifier(unittest.TestCase):
    def check(self, network, tests=Squares(32, seed=1), epochs=3, **options):
        torch.manual_seed(0)
        create = lambda: ImageClassifier(network(num_classes=2), 2, device="cpu", **options)
        classifier = create().fit(Squares(), epochs, batch=16, lr=1e-3, report=lambda _: None)
        self.assertGreater(classifier.evaluate(tests)["accuracy"], .9)
        copy = create()
        copy.load_state_dict(classifier.state_dict())
        if "mc_trials" not in options:
            np.testing.assert_allclose(copy.predict(tests.x)["probabilities"], classifier.predict(tests.x)["probabilities"])
        return classifier, tests

    def test_sliced(self):
        classifier, tests = self.check(resnet18, rates=[1.0, .5, .25])
        for rate in (.5, .25):
            self.assertGreater(classifier.evaluate(tests, rate=rate)["accuracy"], .8)

    def test_label_drift(self):
        self.check(resnet18, label_drift=True)

    def test_gm_regularizer(self):
        losses = []
        classifier = ImageClassifier(resnet18(num_classes=2), 2, gm_regularizer={}, device="cpu")
        classifier.fit(Squares(), 2, batch=16, lr=1e-3, report=lambda epoch: losses.append(epoch["loss"]))
        self.assertTrue(np.isfinite(losses).all() and losses[1] < losses[0])

    def test_self_paced(self):
        self.check(resnet18, self_paced=dict(start=16.0, growth=1.3))

    def test_uncertainty(self):
        network = lambda num_classes: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Dropout(.5),
                                                          torch.nn.Linear(3 * 32 * 32, num_classes))
        classifier, tests = self.check(network, mc_trials=8)
        self.assertGreater(classifier.predict(tests.x)["deviation"].min(), 0)


class Methods(unittest.TestCase):
    def test_gm_regularizer(self):
        """With one Gaussian, the precision becomes 1 / variance, and the gradient is precision * weight."""
        torch.manual_seed(0)
        layer = torch.nn.Linear(200, 100)
        layer.weight.data.normal_(0, .1)
        layer(torch.zeros(1, 200)).sum().backward()          # all gradients of the weights are 0
        regularizer = GMRegularizer(layer, components=1, a=0.0, b=0.0)
        regularizer.add_gradients(epoch=1, step=0, classes=1, train_size=1)
        layer.zero_grad(set_to_none=False)
        regularizer.add_gradients(epoch=1, step=1, classes=1, train_size=1)
        precision = 1 / layer.weight.pow(2).mean()
        torch.testing.assert_close(layer.weight.grad, precision.detach() * layer.weight.detach())

    def test_label_drift(self):
        """A classifier with 80 % accuracy, trained with 50 % and used with 90 % of class 0."""
        rng = np.random.default_rng(0)

        def scores(labels):
            predicted = np.where(rng.random(len(labels)) < .8, labels, 1 - labels)
            return torch.tensor(np.stack([1 - predicted, predicted], 1) * 1.386), torch.tensor(labels)

        adapter = LabelDriftAdapter(2)
        adapter.observe(*scores(rng.integers(0, 2, 20000)))
        adapter.fit()
        output, labels = scores((rng.random(20000) > .9).astype(int))
        corrected = adapter.adapt(output)
        self.assertGreater((corrected.argmax(1) == labels).float().mean(), .88)
        self.assertTrue(torch.allclose(corrected.sum(1), torch.ones(len(labels), dtype=torch.float64)))

    def test_self_paced(self):
        data = SelfPacedDataset(Squares(4), start=2.0, growth=2.0)
        data.report([0, 1, 2, 3], [.4, .6, 1.5, 3.0])
        data.end_epoch(1)                                   # limit 0.5
        self.assertEqual(data.active.tolist(), [1, 2, 3])
        data.end_epoch(3)                                   # limit 2
        self.assertEqual(data.active.tolist(), [3])


class Explanations(unittest.TestCase):
    def test_shapes(self):
        torch.manual_seed(0)
        x = torch.randn(2, 3, 64, 64)
        for network in (resnet18, vgg11_bn, densenet121):
            heat = gradcam(network(num_classes=2).eval(), x)
            self.assertEqual(heat.shape, (2, 64, 64))
            self.assertTrue(0 <= heat.min() and heat.max() <= 1)
        self.assertEqual(overlay(Image.new("L", (80, 60)), heat_layer(heat[0])).size, (80, 60))

    def test_find_the_square(self):
        """The network answers with the brightness at the top left, so only this part can matter."""
        class TopLeft(torch.nn.Module):
            def forward(self, x):
                bright = x[:, :, :16, :16].mean((1, 2, 3))
                return torch.stack([bright, -bright], 1)

        importance = occlusion_map(TopLeft(), Squares(2).x[:1] + 1, torch.tensor([0]), size=8, stride=8)[0]
        self.assertGreater(importance[:16, :16].mean(), 5 * abs(importance[16:, 16:]).mean())

    def test_lime(self):
        """The network answers with the brightness at the top left, so LIME must mark this part."""
        from src.explain.lime import lime_mask, outline

        class TopLeft(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(20.0))

            def forward(self, x):
                bright = self.scale * (x[:, 0, :32, :32].mean((1, 2)) - .2)
                return torch.stack([bright, -bright], 1)

        image = np.random.default_rng(0).integers(60, 200, (64, 64, 3), np.uint8)
        mask = lime_mask(TopLeft(), image, lambda a: torch.from_numpy(a.copy()).permute(2, 0, 1) / 255, 200, 3, seed=0)
        self.assertGreater(mask[:32, :32].mean(), 2 * mask[32:, 32:].mean())
        self.assertEqual(outline(mask).shape, (64, 64, 4))


if __name__ == "__main__":
    unittest.main()
