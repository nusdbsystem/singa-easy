"""Chest X-ray and CIFAR-10. `scripts/get_data.sh` downloads both into data/ (or into $DATA_DIR)."""
import io
import os
import pickle
import random
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[1] / "data"))

XRAY_CLASSES = ["normal", "pneumonia"]
XRAY_NORMALIZE = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
XRAY_TEST_TRANSFORM = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), XRAY_NORMALIZE])
XRAY_TRAIN_TRANSFORM = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), XRAY_NORMALIZE])

CIFAR_NORMALIZE = T.Normalize([v / 255 for v in (125.3, 123.0, 113.9)], [v / 255 for v in (63.0, 62.1, 66.7)])
CIFAR_TEST_TRANSFORM = T.Compose([T.ToTensor(), CIFAR_NORMALIZE])
CIFAR_TRAIN_TRANSFORM = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), CIFAR_NORMALIZE])


class XRay(Dataset):
    """Paediatric chest X-rays: 5,216 for training; 624 test and 16 validation images, together 640 for testing."""

    def __init__(self, split):
        self.images, self.labels, self.part = [], [], []
        for part in {"train": ["train"], "test": ["test", "validation"]}[split]:
            for file in sorted((DATA_DIR / "xray_raw").glob(part + "-*.parquet")):
                table = pq.read_table(file)
                self.images += [image["bytes"] for image in table["image"].to_pylist()]
                self.labels += table["label"].to_pylist()
                self.part += [part] * table.num_rows
        expected = {"train": 5216, "test": 640}[split]
        if len(self.labels) != expected:
            raise RuntimeError(f"{len(self.labels)} X-ray images instead of {expected}: run scripts/get_data.sh")
        self.transform = XRAY_TRAIN_TRANSFORM if split == "train" else XRAY_TEST_TRANSFORM

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(Image.open(io.BytesIO(self.images[i])).convert("RGB")), self.labels[i]


class Cifar10(Dataset):
    """50,000 images for training and 10,000 for testing."""

    def __init__(self, split):
        names = [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
        images, self.labels = [], []
        with tarfile.open(DATA_DIR / "cifar10/cifar-10-python.tar.gz") as archive:    # get_data.sh checks its MD5
            for name in names:
                content = pickle.load(archive.extractfile("cifar-10-batches-py/" + name), encoding="latin1")
                images.append(content["data"])
                self.labels += content["labels"]
        self.images = np.concatenate(images).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        self.part = [split] * len(self.labels)
        self.transform = CIFAR_TRAIN_TRANSFORM if split == "train" else CIFAR_TEST_TRANSFORM

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.images[i])), self.labels[i]


def load_dataset(name, split):
    """name: "xray" or "cifar10"; split: "train" or "test"."""
    return {"xray": XRay, "cifar10": Cifar10}[name](split)


def _seed_worker(_):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def train_loader(dataset, batch_size, seed, workers):
    """Mini-batches in random order; the same seed gives the same order and the same augmentation."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size, shuffle=True, num_workers=workers, pin_memory=True, generator=generator,
                      worker_init_fn=_seed_worker, persistent_workers=workers > 0)


def test_tensors(dataset, workers=4):
    """The whole test set as tensors in one fixed random order: images, labels and the order."""
    order = np.random.default_rng(0).permutation(len(dataset))
    images, labels = zip(*DataLoader(Subset(dataset, order.tolist()), 128, num_workers=workers))
    return torch.cat(images), torch.cat(labels), order
