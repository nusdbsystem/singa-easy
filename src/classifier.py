"""Train, test and use an image classifier together with the methods of this package.

    from torchvision.models import vgg11_bn
    from src.classifier import ImageClassifier

    classifier = ImageClassifier(vgg11_bn(num_classes=2), classes=2, rates=[1.0, 0.75, 0.5], mc_trials=10)
    classifier.fit(train_set, epochs=10)                 # any PyTorch dataset of (image tensor, label)
    print(classifier.evaluate(test_set))                 # loss, accuracy and F1 score
    result = classifier.predict(images, rate=0.5)        # probabilities, uncertainty

`src.train` is the separate, deterministic program for the experiments of the paper.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .methods import (GMRegularizer, LabelDriftAdapter, SelfPacedDataset, enable_mc_dropout,
                      predict_with_uncertainty)
from .slicing import make_sliceable, set_rate, sliced_backward

OPTIMIZERS = {"adam": torch.optim.Adam, "rmsprop": torch.optim.RMSprop, "sgd": torch.optim.SGD}


class _Indexed(torch.utils.data.Dataset):
    """Adds the index to every sample, like SelfPacedDataset."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        return (i, *self.dataset[i])


class ImageClassifier:
    """
    network         any network with an output for every class
    rates           slice rates for model slicing, largest first; None trains the network as it is
    groups          groups of the group normalisation of the sliced network; 0: one batch normalisation per rate
    self_paced      dict(start=..., growth=...) for SelfPacedDataset, or None
    gm_regularizer  parameters of GMRegularizer as a dict, or None
    label_drift     correct the predictions for label drift; `evaluate` on validation data comes first
    mc_trials       number of dropout trials per prediction; 0 switches the uncertainty off
    """

    def __init__(self, network, classes, rates=None, groups=8, self_paced=None, gm_regularizer=None,
                 label_drift=False, mc_trials=0, device=None):
        self.classes, self.rates, self.mc_trials = classes, rates or [1.0], mc_trials
        self.self_paced, self.gm_regularizer = self_paced, gm_regularizer
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if mc_trials:
            enable_mc_dropout(network)
        if rates:
            make_sliceable(network, rates, groups)
        self.network = network.to(self.device)
        self.drift = LabelDriftAdapter(classes) if label_drift else None
        self.loss_function = nn.MultiLabelSoftMarginLoss()

    def _to_device(self, images, labels):
        """Images and one-hot labels on the device."""
        return images.to(self.device), F.one_hot(labels.long(), self.classes).float().to(self.device)

    def fit(self, dataset, epochs, batch=32, lr=1e-4, optimizer="adam", weight_decay=0.0, seed=0, workers=0,
            report=print):
        """Train the network. `report` receives a dict with the loss of the full model after every epoch."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        data = SelfPacedDataset(dataset, **self.self_paced) if self.self_paced is not None else _Indexed(dataset)
        loader = DataLoader(data, batch, shuffle=True, num_workers=workers)
        optimizer = OPTIMIZERS[optimizer](self.network.parameters(), lr=lr, weight_decay=weight_decay)
        regularizer = GMRegularizer(self.network, **self.gm_regularizer) if self.gm_regularizer is not None else None

        for epoch in range(1, epochs + 1):
            self.network.train()
            losses = []
            for step, (indices, images, labels) in enumerate(loader):
                x, y = self._to_device(images, labels)
                optimizer.zero_grad()
                loss = sliced_backward(self.network, x, y, self.loss_function, len(self.rates), rng)[0].item()
                if regularizer:
                    regularizer.add_gradients(epoch, step, self.classes, len(dataset), weight_decay)
                optimizer.step()
                if self.self_paced is not None:
                    data.report(indices, loss)
                losses.append(loss)
            if self.self_paced is not None:
                data.end_epoch(epoch)
            report(dict(epoch=epoch, loss=float(np.mean(losses))))
        return self

    @torch.no_grad()
    def evaluate(self, dataset, batch=32, rate=1.0):
        """Loss, accuracy and F1 score (mean over the classes, weighted by their number of images)."""
        self._select(rate)
        losses, scores, truth = [], [], []
        for images, labels in DataLoader(dataset, batch):
            x, y = self._to_device(images, labels)
            output = self.network(x)
            losses.append(self.loss_function(output, y).item())
            scores.append(output.cpu())
            truth.append(labels)
        scores, truth = torch.cat(scores), torch.cat(truth).long()
        if self.drift:
            self.drift.observe(scores, truth)
            self.drift.fit()
        predicted, true = scores.sigmoid() >= 0.5, F.one_hot(truth, self.classes).bool()
        f1 = 2 * (predicted & true).sum(0) / (predicted.sum(0) + true.sum(0)).clamp_min(1)
        return dict(loss=float(np.mean(losses)), accuracy=float((scores.argmax(1) == truth).float().mean()),
                    f1=float((f1 * true.sum(0)).sum() / len(truth)))

    def predict(self, images, rate=1.0):
        """Probabilities [n, classes] and, with mc_trials, their standard deviation, as NumPy arrays."""
        self._select(rate)
        images = images.to(self.device)
        mean, deviation = predict_with_uncertainty(self._probabilities, images, max(1, self.mc_trials))
        result = dict(probabilities=mean.cpu().numpy())
        if self.mc_trials:
            result["deviation"] = deviation.cpu().numpy()
        return result

    def _probabilities(self, x):
        scores = self.network(x)
        return self.drift.adapt(scores) if self.drift else scores.sigmoid()

    def _select(self, rate):
        """Switch to the sub-model with this slice rate."""
        if rate not in self.rates:
            raise ValueError(f"slice rate {rate} is not one of {self.rates}")
        set_rate(self.network, list(self.rates).index(rate))
        self.network.eval()

    def state_dict(self):
        """Everything that has to be stored after the training."""
        state = dict(network={k: v.cpu() for k, v in self.network.state_dict().items()})
        if self.drift:
            state["label_drift"] = self.drift.inverse
        return state

    def load_state_dict(self, state):
        self.network.load_state_dict(state["network"])
        if self.drift:
            self.drift.inverse = state["label_drift"]
