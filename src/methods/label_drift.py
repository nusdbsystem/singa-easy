"""Adaptation to label drift: the classes occur more or less often in the field than in the training data.

The confusion matrix on validation data and the classes predicted for new data give the ratio between the new and
the old frequency of every class. The predicted probabilities are multiplied by this ratio and scaled to a sum of one.

Method: Lipton et al., "Detecting and Correcting for Label Shift with Black Box Predictors", ICML 2018.
"""
import torch


class LabelDriftAdapter:
    """`observe` the validation data, `fit` once, then `adapt` the scores of new data."""

    def __init__(self, classes):
        self.classes = classes
        self.confusion = torch.zeros(classes, classes, dtype=torch.float64)     # [predicted, true]
        self.inverse = None

    def observe(self, scores, labels):
        predicted = scores.argmax(1).cpu()
        ones = torch.ones(len(predicted), dtype=torch.float64)
        self.confusion.index_put_((predicted, labels.cpu().long()), ones, accumulate=True)

    def fit(self):
        """Every class must occur in the validation data, otherwise the matrix has no inverse."""
        self.inverse = torch.linalg.inv(self.confusion / self.confusion.sum())

    def adapt(self, scores):
        """Probabilities, corrected with the class frequencies in this batch."""
        frequency = torch.bincount(scores.argmax(1), minlength=self.classes).double() / len(scores)
        ratio = self.inverse.to(scores.device) @ frequency
        corrected = (scores.softmax(1) * ratio).clamp_min(0)            # a ratio estimated from few images can be negative
        return corrected / corrected.sum(1, keepdim=True)
