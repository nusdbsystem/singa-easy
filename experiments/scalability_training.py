"""Tuning on several workers: the time that 1 to 16 parallel workers need for 64 training jobs.

    python experiments/scalability_training.py --workers 1 2 4 8 16

Every job trains a multi-layer perceptron with random hyper-parameters (learning rate, number and size of the hidden
layers) on 1,000 grey images of 50 x 50 pixels from 10 classes (CIFAR-10). Every worker has one CPU core and takes the
next job as soon as it is free. The 64 jobs are the same for every number of workers.
Writes experiments/results/summary/scalability_training.csv.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import Cifar10

OUT = ROOT / "experiments/results/summary/scalability_training.csv"
JOBS, IMAGES, SIZE, BATCH = 64, 1000, 50, 32


def training_data():
    """The first 100 test images of every class, grey and enlarged: [1000, 2500] and [1000]."""
    dataset = Cifar10("test")
    labels = np.array(dataset.labels)
    chosen = np.concatenate([np.flatnonzero(labels == c)[:IMAGES // 10] for c in range(10)])
    images = torch.from_numpy(dataset.images[chosen]).permute(0, 3, 1, 2) / 255
    images = TF.resize(TF.rgb_to_grayscale(images), [SIZE, SIZE], antialias=True)
    return images.flatten(1), torch.from_numpy(labels[chosen])


def random_jobs(seed=0):
    rng = np.random.default_rng(seed)
    return [dict(seed=k, lr=float(10 ** rng.uniform(-4, -2)), layers=int(rng.integers(1, 5)),
                 width=int(rng.choice([128, 256, 512]))) for k in range(JOBS)]


def train(job, x, y, epochs):
    torch.manual_seed(job["seed"])
    sizes = [x.shape[1], *[job["width"]] * job["layers"]]
    layers = [layer for a, b in zip(sizes, sizes[1:]) for layer in (nn.Linear(a, b), nn.ReLU())]
    model = nn.Sequential(*layers, nn.Linear(sizes[-1], 10))
    optimizer = torch.optim.Adam(model.parameters(), job["lr"])
    for _ in range(epochs):
        for part in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x[part]), y[part]).backward()
            optimizer.step()


def worker(core, x, y, epochs, jobs, ready, start, finished):
    os.sched_setaffinity(0, {core})
    torch.set_num_threads(1)
    train(dict(seed=0, lr=1e-3, layers=1, width=128), x, y, 1)            # warm-up
    ready.put(core)
    start.wait()
    while (job := jobs.get()) is not None:
        train(job, x, y, epochs)
    finished.put(core)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    cores = sorted(os.sched_getaffinity(0))
    if max(args.workers) > len(cores):
        raise SystemExit(f"{max(args.workers)} workers need as many CPU cores; this process may use {len(cores)}")
    x, y = training_data()
    context = mp.get_context("spawn")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", buffering=1) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["workers", "seconds", "jobs", "epochs"])
        for count in args.workers:
            jobs, ready, finished, start = context.Queue(), context.Queue(), context.Queue(), context.Event()
            for job in [*random_jobs(), *[None] * count]:
                jobs.put(job)
            processes = [context.Process(target=worker, args=(core, x, y, args.epochs, jobs, ready, start, finished))
                         for core in cores[:count]]
            for process in processes:
                process.start()
            for _ in processes:
                ready.get()
            begin = time.perf_counter()
            start.set()
            for _ in processes:
                finished.get()
            seconds = time.perf_counter() - begin
            for process in processes:
                process.join()
            writer.writerow([count, f"{seconds:.2f}", JOBS, args.epochs])
            print(f"{count} workers: {seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()
