"""How much faster are the sub-models? Time per mini-batch for several mini-batch sizes, with random images.

    python experiments/measure_speed.py cifar10      -> experiments/results/summary/cifar10_batch_size.csv
    python experiments/measure_speed.py xray         -> experiments/results/summary/time_rates.csv
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.networks import RATES, build
from src.slicing import set_rate

OUT = ROOT / "experiments/results/summary"


def forward_ms(model, x, repeats=60, warm_up=20):
    """Median GPU time of the forward pass."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    milliseconds = []
    for _ in range(repeats):
        start.record()
        model(x)
        end.record()
        torch.cuda.synchronize()
        milliseconds.append(start.elapsed_time(end))
    return float(np.median(milliseconds[warm_up:]))


def answer_ms(model, batches, repeats, warm_up=6):
    """Median wall-clock time from the images in main memory to the answers in main memory."""
    milliseconds = []
    for k in range(warm_up + repeats):
        start = time.perf_counter()
        model(batches[k % len(batches)].cuda(non_blocking=True)).argmax(1).cpu()
        milliseconds.append(1000 * (time.perf_counter() - start))
    return float(np.median(milliseconds[warm_up:]))


def measure_cifar10(writer):
    model = build("cifar10").cuda().eval()
    writer.writerow(["batch", *[f"ms_{rate}" for rate in RATES]])
    for size in (32, 64, 128, 256, 512, 1024, 2048):
        x, row = torch.randn(size, 3, 32, 32, device="cuda"), []
        for index in range(len(RATES)):
            set_rate(model, index)
            row.append(forward_ms(model, x))
        writer.writerow([size, *[f"{ms:.3f}" for ms in row]])


def measure_xray(writer):
    rates = [k / 8 for k in range(8, 0, -1)]
    model = build("xray", rates).cuda().eval()
    writer.writerow(["batch", "rate", "ms_per_batch", "ms_per_image"])
    for size in (32, 64, 128, 256):
        batches = [torch.randn(size, 3, 224, 224).pin_memory() for _ in range(3)]
        for index, rate in enumerate(rates):
            set_rate(model, index)
            ms = answer_ms(model, batches, repeats=max(12, 1600 // size))
            writer.writerow([size, rate, f"{ms:.3f}", f"{ms / size:.4f}"])


if __name__ == "__main__":
    name, measure = {"cifar10": ("cifar10_batch_size.csv", measure_cifar10),
                     "xray": ("time_rates.csv", measure_xray)}[sys.argv[1]]
    OUT.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    with open(OUT / name, "w", newline="") as file, torch.inference_mode():
        measure(csv.writer(file, lineterminator="\n"))
    print((OUT / name).read_text())
