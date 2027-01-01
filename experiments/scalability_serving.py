"""One request on several GPUs: the mini-batches are divided among the GPUs, and every GPU has its own scheduler.

    python experiments/scalability_serving.py --run experiments/results/xray_wide --serving experiments/results/serving_xray_wide --gpus 1 2

Accuracy and times come from info.json in the --serving folder; the effective accuracy of the request is the mean
over the GPUs. Writes experiments/results/summary/scalability_serving.csv.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_dataset, test_tensors
from src.networks import load_run
from src.serve import Server

OUT = ROOT / "experiments/results/summary/scalability_serving.csv"


def worker(gpu, run, info, tasks, results, start):
    """One process per GPU: waits for its share of the next request and serves it."""
    torch.cuda.set_device(gpu)
    torch.set_num_threads(2)
    model, state = load_run(run)
    images, labels, _ = test_tensors(load_dataset(state["config"]["dataset"], "test"), workers=0)
    server = Server(model, images, labels, len(info["rates"]), info["batch"])
    server.warm_up()
    results.put("ready")
    while (n_batches := tasks.get()) is not None:
        start.wait()                                       # all GPUs begin at the same time
        _, done, correct, seconds = server.serve_online(info["accuracy"], info["wall_s"], n_batches, info["budget_s"])
        results.put((gpu, done, correct, seconds))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--serving", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[1, 2], help="numbers of GPUs to compare")
    parser.add_argument("--loads", type=int, nargs="+", help="mini-batches per request",
                        default=[100, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000])
    args = parser.parse_args()
    info = json.loads((args.serving / "info.json").read_text())

    context = mp.get_context("spawn")
    with open(OUT, "w", newline="", buffering=1) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["gpus", "images", "done", "correct", "seconds", "effective_accuracy"])
        for count in args.gpus:
            results, start = context.Queue(), context.Barrier(count)
            tasks = [context.Queue() for _ in range(count)]
            processes = [context.Process(target=worker, args=(g, args.run, info, tasks[g], results, start), daemon=True)
                         for g in range(count)]
            for process in processes:
                process.start()
            for _ in processes:
                results.get()
            for n in args.loads:
                for g in range(count):
                    tasks[g].put(n // count + (g < n % count))
                answers = [results.get() for _ in range(count)]
                done, correct = sum(a[1] for a in answers), sum(a[2] for a in answers)
                row = [count, n * info["batch"], done * info["batch"], correct, f"{max(a[3] for a in answers):.4f}",
                       f"{correct / (n * info['batch']):.6f}"]
                writer.writerow(row)
                print(*row, flush=True)
            for queue in tasks:
                queue.put(None)
            for process in processes:
                process.join()


if __name__ == "__main__":
    main()
