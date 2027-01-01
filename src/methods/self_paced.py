"""Self-paced learning: samples with a low loss are left out of the next epochs, and the limit rises every epoch."""
import numpy as np
from torch.utils.data import Dataset


class SelfPacedDataset(Dataset):
    """Wraps a training set. It returns (index, image, label), so that the loss of a sample can be reported.

    The limit is growth^(epoch - 1) / start: samples whose last loss is not above it are skipped.
    """

    def __init__(self, dataset, start=16.0, growth=1.3):
        self.dataset, self.start, self.growth = dataset, start, growth
        self.losses = np.zeros(len(dataset))
        self.active = np.arange(len(dataset))

    def __len__(self):
        return len(self.active)

    def __getitem__(self, i):
        index = int(self.active[i])
        return (index, *self.dataset[index])

    def report(self, indices, loss):
        """Store the loss of the samples of one mini-batch."""
        self.losses[np.asarray(indices)] = loss

    def end_epoch(self, epoch):
        """Choose the samples for the next epoch; `epoch` counts from 1. If none is left, all are used again."""
        limit = self.growth**(epoch - 1) / self.start
        active = np.flatnonzero(self.losses > limit)
        self.active = active if len(active) else np.arange(len(self.dataset))
