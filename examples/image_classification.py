"""Train a chest X-ray classifier with one of the methods in src, and classify a few images.

    python examples/image_classification.py slicing          one network at four sizes
    python examples/image_classification.py uncertainty      a probability and its deviation (Monte Carlo dropout)
    python examples/image_classification.py self_paced       easy images first
    python examples/image_classification.py regularizer      adaptive regularisation with a Gaussian mixture
    python examples/image_classification.py label_drift      the share of pneumonia differs between training and test

To use other images, replace `load_dataset` by any PyTorch dataset of (image tensor, label).
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classifier import ImageClassifier
from src.data import XRAY_CLASSES, load_dataset


def resnet():
    network = models.resnet18(weights="DEFAULT")
    network.fc = nn.Linear(network.fc.in_features, len(XRAY_CLASSES))
    return network


def vgg():
    network = models.vgg11_bn(weights="DEFAULT")                        # it has dropout layers
    network.classifier[6] = nn.Linear(4096, len(XRAY_CLASSES))
    return network


METHODS = {
    "slicing": (resnet, dict(rates=[1.0, 0.75, 0.5, 0.25])),
    "uncertainty": (vgg, dict(mc_trials=10)),
    "self_paced": (resnet, dict(self_paced={})),
    "regularizer": (resnet, dict(gm_regularizer={})),
    "label_drift": (resnet, dict(label_drift=True)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    create, options = METHODS[args.method]
    train, test = load_dataset("xray", "train"), load_dataset("xray", "test")

    classifier = ImageClassifier(create(), len(XRAY_CLASSES), **options)
    classifier.fit(train, args.epochs, workers=args.workers)
    for rate in classifier.rates:
        print(f"slice rate {rate}:", classifier.evaluate(test, rate=rate))

    images = torch.stack([test[i][0] for i in (0, 1, 234, 235)])
    print(classifier.predict(images))


if __name__ == "__main__":
    main()
