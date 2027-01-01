"""SINGA-Easy, Clipper and Model-Switching on the same stream of requests, on one GPU.

    python experiments/baselines.py --run experiments/results/xray_wide --serving experiments/results/serving_xray_wide

Requests with 640, 1,280 or 1,920 images arrive at random times (Poisson process). Every request has the same time budget.
An answer counts if it is correct and in time. The effective accuracy is the share of these answers in all images that
arrived. Writes experiments/results/summary/baselines.csv.

`Clipper` and `ModelSwitching` are the main algorithms of two papers in short, not the original systems. They use the
sub-models of the same sliced network.

Clipper (Crankshaw et al., NSDI 2017) learns which model is the most accurate:

    when a request arrives:
        choose a model i with probability p_i = s_i / sum(s)              model selection with Exp3 (section 5.1)
        put the images into the queue of model i
    whenever the GPU is free:
        take up to b_i images from the queue with the oldest image        adaptive batching (section 4.3.1)
        drop the images whose time is over, answer the others
        b_i = b_i + a fixed step, or 0.9 b_i if the batch took longer than the objective
        s_i = s_i exp(-eta loss / p_i)                                    feedback: loss = share of wrong answers

Model-Switching (Zhang et al., HotCloud 2020) runs on top of Clipper and changes the model with the load:

    every second:
        Q = images per second that arrived in the last few seconds (`switching_2`: 2 s)
        use the model with the highest effective accuracy at load Q, according to its profile (section 3.2.3)

Both get some help here: a batch may use only a tenth of the time budget, so that no image waits long for its batch.
Clipper chooses again for every 64 images, and a warm-up lets Exp3 learn the accuracy of the models. With `clipper_time`, an image that is dropped or late also counts as a loss, so that Exp3 notices the load as well; it sees
the whole stream once before it is measured.
"""
import argparse
import csv
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_dataset, test_tensors
from src.networks import load_run
from src.request_queue import RequestQueue
from src.scheduler import ImageScheduler
from src.serve import Server
from src.slicing import set_rate

OUT = ROOT / "experiments/results/summary/baselines.csv"


class Clipper:
    """The unit of all numbers of images is one mini-batch of the server (64 images)."""

    def __init__(self, server, models, objective, learn_time=False, eta=0.1, seed=0):
        self.server, self.models, self.objective, self.learn_time, self.eta = server, models, objective, learn_time, eta
        self.weight = np.ones(len(models))
        self.size = np.ones(len(models))                                 # largest batch of every model
        self.queues = [deque() for _ in models]                          # (end of the budget, mini-batch)
        self.rng = np.random.default_rng(seed)

    def select(self):
        return int(self.rng.choice(len(self.models), p=self.weight / self.weight.sum()))

    def feedback(self, i, loss):
        self.weight[i] *= np.exp(-self.eta * loss * self.weight.sum() / self.weight[i])
        self.weight = np.maximum(self.weight / self.weight.max(), 1e-6)

    def arrive(self, n_batches, end):
        for k in range(n_batches):
            self.queues[self.select()].append((end, k))

    def work(self):
        """One batch. Returns the number of correct answers that were in time."""
        i = min((i for i, queue in enumerate(self.queues) if queue), key=lambda i: self.queues[i][0])
        batch, queue, begin = [], self.queues[i], time.perf_counter()
        while queue and len(batch) < int(self.size[i]):
            end, k = queue.popleft()
            if end > begin:
                batch.append((end, k))
            elif self.learn_time:
                self.feedback(i, 1.0)
        if not batch:
            return 0
        right = self.answer(self.models[i], [k for _, k in batch])
        now = time.perf_counter()
        if now - begin > self.objective:
            self.size[i] = max(1, 0.9 * self.size[i])
        elif len(batch) == int(self.size[i]):                            # a batch that was not full says nothing
            self.size[i] += 1
        correct = 0
        for (end, _), n in zip(batch, right):
            in_time = now <= end
            correct += n if in_time else 0
            self.feedback(i, 1.0 if self.learn_time and not in_time else 1 - n / self.server.batch)
        return correct

    @torch.inference_mode()
    def answer(self, model, batches):
        """Correct answers in every mini-batch; all mini-batches go through the network together."""
        server = self.server
        set_rate(server.model, model)
        x = torch.cat([server.images[k % len(server.images)].cuda(non_blocking=True) for k in batches])
        predicted = server.model(x).argmax(1).cpu().numpy().reshape(len(batches), -1)
        return [int((p == server.labels[k % len(server.labels)]).sum()) for p, k in zip(predicted, batches)]

    def serve(self, requests, budget):
        """requests: (arrival in seconds, mini-batches)"""
        start, waiting, correct = time.perf_counter(), deque(requests), 0
        while waiting or any(self.queues):
            now = time.perf_counter() - start
            while waiting and waiting[0][0] <= now:
                arrival, n_batches = waiting.popleft()
                self.arrive(n_batches, start + arrival + budget)
            if any(self.queues):
                correct += self.work()
            elif waiting:
                time.sleep(max(0, waiting[0][0] - now))
        return correct


class ModelSwitching(Clipper):
    """One queue and one model at a time."""

    def __init__(self, server, info, objective, budget, window, period=1.0):
        super().__init__(server, [0], objective)
        self.accuracy, self.times, self.budget, self.window, self.period = info["accuracy"], info["wall_s"], budget, window, period
        self.arrivals, self.checked = deque(), float("-inf")
        self.profile = {}

    def arrive(self, n_batches, end):
        self.arrivals.append((end - self.budget, n_batches))
        super().arrive(n_batches, end)

    def work(self):
        now = time.perf_counter()
        if now - self.checked >= self.period:
            while self.arrivals and self.arrivals[0][0] < now - self.window:
                self.arrivals.popleft()
            self.checked, self.models = now, [self.choose(sum(n for _, n in self.arrivals) / self.window)]
        return super().work()

    def choose(self, load):
        """The best model for a load in mini-batches per second."""
        load = max(1.0, round(2 * load) / 2)
        if load not in self.profile:
            self.profile[load] = int(np.argmax([self.effective_accuracy(i, load) for i in range(len(self.times))]))
        return self.profile[load]

    def effective_accuracy(self, i, load):
        """From a simulation of 2,000 requests of the same kind, with the measured time and accuracy of the model."""
        tests, free, done, total = len(self.server.images), 0.0, 0, 0
        for arrival, n_batches in stream(load, 2000 * 2 * tests / load, tests, 1, seed=1):
            free = max(free, arrival)
            in_time = min(n_batches, max(0, int((arrival + self.budget - free) / self.times[i])))
            free += in_time * self.times[i]
            done, total = done + in_time, total + n_batches
        return self.accuracy[i] * done / total


def serve_singa_easy(server, info, by_image, requests, budget):
    """One worker behind the request queue; by_image: an ImageScheduler, or None for the online scheduler."""
    def answer(n_batches, time_left):
        if time_left() <= 0:
            return 0
        if by_image:
            return server.serve_by_image(by_image, n_batches, time_left)[2]
        return server.serve_online(info["accuracy"], info["wall_s"], n_batches, time_left)[2]

    queue, futures, start = RequestQueue(answer, seconds_per_image=min(info["wall_s"])), [], time.perf_counter()
    for arrival, n_batches in requests:
        time.sleep(max(0, start + arrival - time.perf_counter()))
        futures.append(queue.submit(n_batches, n_batches, budget))
    return sum(future.result() for future in futures)


def stream(images_per_second, seconds, test_batches, batch, seed):
    """Every request contains the whole test set one, two or three times."""
    rng, now, requests = np.random.default_rng(seed), 0.0, []
    while True:
        now += rng.exponential(2 * test_batches * batch / images_per_second)
        if now > seconds:
            return requests
        requests.append((now, int(rng.integers(1, 4)) * test_batches))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--serving", type=Path, required=True, help="folder written by src.serve")
    parser.add_argument("--loads", type=int, nargs="+", help="arriving images per second",
                        default=[500, 1000, 2000, 3000, 4000, 5000, 6000, 8000])
    parser.add_argument("--budget", type=float, default=2.0, help="time budget of every request in seconds")
    parser.add_argument("--seconds", type=float, default=15.0, help="length of the stream")
    parser.add_argument("--methods", nargs="+", help="default: all; rate_<slice rate>, clipper, clipper_time, "
                                                     "switching_<seconds>, scheduler, by_image")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    info = json.loads((args.serving / "info.json").read_text())
    model, state = load_run(args.run)
    images, labels, _ = test_tensors(load_dataset(state["config"]["dataset"], "test"))
    server = Server(model, images, labels, len(info["rates"]), info["batch"])
    server.warm_up()
    confidence, right = server.calibrate()
    by_image, budget, everything = ImageScheduler(confidence, right, info["wall_s"]), args.budget, range(len(info["rates"]))

    for index in everything:                                             # cuDNN tests its algorithms for every new size
        for size in range(1, int(1.3 * budget / 10 / info["wall_s"][index]) + 2):
            Clipper(server, everything, 1).answer(index, range(size))
    loss = 1 - right.reshape(len(right), -1, server.batch).mean(2)       # [model, mini-batch]

    def serve_clipper(learn_time, requests):
        clipper = Clipper(server, everything, budget / 10, learn_time)
        for k in range(2000):
            chosen = clipper.select()
            clipper.feedback(chosen, loss[chosen, k % loss.shape[1]])
        if learn_time:
            clipper.serve(requests, budget)                              # learns the load, does not count
        return clipper.serve(requests, budget)

    switching = {f"switching_{window}": ModelSwitching(server, info, budget / 10, budget, window) for window in (1, 2, 4)}
    for system in switching.values():                                    # the profile is made before the requests come
        for load in range(1, 2 * 8000 // server.batch):
            system.choose(load / 2)

    def serve_switching(system, requests):
        system.arrivals.clear()
        return system.serve(requests, budget)

    methods = {f"rate_{rate}": lambda requests, i=i: Clipper(server, [i], budget / 10).serve(requests, budget)
               for i, rate in enumerate(info["rates"])}
    methods |= {"clipper": lambda requests: serve_clipper(False, requests),
                "clipper_time": lambda requests: serve_clipper(True, requests),
                **{name: lambda requests, system=system: serve_switching(system, requests) for name, system in switching.items()},
                "scheduler": lambda requests: serve_singa_easy(server, info, None, requests, budget),
                "by_image": lambda requests: serve_singa_easy(server, info, by_image, requests, budget)}
    methods = {name: methods[name] for name in args.methods or methods}
    with open(args.out, "w", newline="", buffering=1) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["images_per_second", "requests", "images", "method", "correct", "effective_accuracy"])
        for load in args.loads:
            requests = stream(load, args.seconds, len(server.images), server.batch, seed=load)
            total = sum(n for _, n in requests) * server.batch
            for name, serve in methods.items():
                correct = serve(requests)
                writer.writerow([load, len(requests), total, name, correct, f"{correct / total:.6f}"])
                print(load, len(requests), total, name, f"{correct / total:.4f}", flush=True)


if __name__ == "__main__":
    main()
