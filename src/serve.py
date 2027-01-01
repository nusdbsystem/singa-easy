"""Serve requests on one GPU within a time budget and measure the effective accuracy.

    python -m src.serve --run experiments/results/xray_paper --out experiments/results/serving_xray_paper

A request has N mini-batches. The output folder gets four files:

  info.json      accuracy and time per mini-batch of every sub-model, and the curves for scheduling by image; the
                 schedulers work with these numbers
  model.csv      GPU time of the forward passes, every sub-model alone
  schedule.csv   the same for the plan of the scheduler
  budget.csv     requests served with a real time budget. An answer counts if it is correct and back in main memory in
                 time. Methods: every sub-model alone; `scheduler`, one plan for the whole request; `online`, the
                 plan is computed again before every mini-batch; `image`, the least certain answers of a small
                 sub-model are corrected by a large one
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import load_dataset, test_tensors
from .networks import load_run
from .scheduler import ImageScheduler, OnlineScheduler, effective_accuracy, schedule
from .slicing import set_rate

LOADS = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 100, 120, 140, 150, 160, 170, 180, 200, 250, 300, 350, 400, 450,
         550, 600, 650, 700, 750, 800, 1000]


class Server:
    """A sliced network on the GPU that answers requests made of test images."""

    def __init__(self, model, images, labels, n_rates, batch=32):
        self.model, self.n_rates, self.batch = model.cuda().eval(), n_rates, batch
        complete = len(labels) // batch * batch
        self.pool, self.truth = images[:complete].pin_memory(), labels[:complete].numpy()
        self.images = self.pool.split(batch)
        self.labels = [y.numpy() for y in labels[:complete].split(batch)]
        self.start, self.end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.backends.cudnn.benchmark = True

    def alone(self, index, n_batches):
        """The plan that runs everything on one sub-model."""
        return [n_batches if i == index else 0 for i in range(self.n_rates)]

    def warm_up(self, n_batches=60):
        for index in range(self.n_rates):
            self.forward_time(self.alone(index, n_batches))

    def _answer(self, k):
        """Predicted classes of mini-batch k, back in main memory, and the number of correct ones."""
        k %= len(self.images)
        predicted = self.model(self.images[k].cuda(non_blocking=True)).argmax(1).cpu().numpy()
        return int((predicted == self.labels[k]).sum())

    @torch.inference_mode()
    def forward_time(self, plan):
        """GPU time of the forward passes in ms, without copies, and the number of correct answers."""
        milliseconds, correct, k = 0.0, 0, 0
        for index, n_batches in enumerate(plan):
            set_rate(self.model, index)
            for _ in range(n_batches):
                x, y = self.images[k % len(self.images)].cuda(non_blocking=True), self.labels[k % len(self.images)]
                self.start.record()
                scores = self.model(x)
                self.end.record()
                torch.cuda.synchronize()
                milliseconds += self.start.elapsed_time(self.end)
                correct += int((scores.argmax(1).cpu().numpy() == y).sum())
                k += 1
        return milliseconds, correct

    @torch.inference_mode()
    def serve(self, plan, budget):
        """Run a fixed plan until it is finished or the time budget is used up.

        Returns the mini-batches and the correct answers that were ready in time, and the seconds.
        """
        done = correct = 0
        start = time.perf_counter()
        for index, n_batches in enumerate(plan):
            set_rate(self.model, index)
            for _ in range(n_batches):
                right = self._answer(done)
                seconds = time.perf_counter() - start
                if seconds > budget:
                    return done, correct, seconds
                done += 1
                correct += right
        return done, correct, time.perf_counter() - start

    @torch.inference_mode()
    def serve_online(self, accuracy, times, n_batches, budget, steps=None):
        """The same with the online scheduler. Also returns how many mini-batches every sub-model finished in time.

        budget   seconds, or a Budget of the request queue, which can become shorter while the request is served
        steps    a list that receives (sub-model, seconds since the start) for every finished mini-batch
        """
        limit, latest = (budget, budget.latest) if callable(budget) else (lambda: budget, budget)
        used, correct, last = [0] * self.n_rates, 0, None
        start, now = time.perf_counter(), 0.0
        scheduler = OnlineScheduler(accuracy, times, n_batches, limit())
        for k in range(n_batches):
            index = scheduler.next(now, limit())
            if index != last:
                set_rate(self.model, index)
                last = index
            right = self._answer(k)
            before, now = now, time.perf_counter() - start
            if now > latest:
                break
            scheduler.done(index, now - before)
            used[index] += 1
            correct += right
            if steps is not None:
                steps.append((index, now))
        return used, sum(used), correct, now

    @torch.inference_mode()
    def _answer_with_confidence(self, x):
        """Predicted class and its probability for a mini-batch on the GPU, as one tensor on the GPU."""
        probability, predicted = self.model(x).softmax(1).max(1)
        return torch.stack([predicted.float(), probability])

    @torch.inference_mode()
    def calibrate(self):
        """Confidence and correctness of every sub-model for every image: two arrays [sub-model, image]."""
        confidence, correct = [], []
        for index in range(self.n_rates):
            set_rate(self.model, index)
            answers = [self._answer_with_confidence(x.cuda(non_blocking=True)).cpu() for x in self.images]
            predicted, probability = torch.cat(answers, 1).numpy()
            confidence.append(probability)
            correct.append(predicted == self.truth)
        return np.stack(confidence), np.stack(correct)

    @torch.inference_mode()
    def serve_by_image(self, scheduler, n_batches, budget, steps=None):
        """Serve with an ImageScheduler. Every image keeps its first answer until the corrected one is there."""
        limit, latest = (budget, budget.latest) if callable(budget) else (lambda: budget, budget)
        pair, _ = scheduler.plan(n_batches, limit())
        if pair is None:
            return self.serve_online(scheduler.accuracy, scheduler.times, n_batches, budget, steps)
        steps = [] if steps is None else steps
        large, small = pair
        used, start = [0] * self.n_rates, time.perf_counter()
        images = np.arange(n_batches * self.batch) % len(self.truth)       # the request repeats the test images
        predicted = np.full(len(images), -1)
        confidence = np.zeros(len(images))

        set_rate(self.model, small)
        for k in range(n_batches):
            answer = self._answer_with_confidence(self.images[k % len(self.images)].cuda(non_blocking=True)).cpu()
            now = time.perf_counter() - start
            if now > latest:
                break
            part = slice(k * self.batch, (k + 1) * self.batch)
            predicted[part], confidence[part] = answer.numpy()
            used[small] += 1
            steps.append((small, now))

        if used[small] == n_batches:
            set_rate(self.model, large)
            parts = np.array_split(np.argsort(confidence, kind="stable"), n_batches)      # least certain images first
            batch = self._gather(images[parts[0]])
            for k, part in enumerate(parts):
                answer = self.model(batch.cuda(non_blocking=True)).argmax(1)
                if k + 1 < n_batches:
                    batch = self._gather(images[parts[k + 1]])           # collect the next images while the GPU works
                answer = answer.cpu().numpy()
                now = time.perf_counter() - start
                if now > latest:
                    break
                predicted[part] = answer
                used[large] += 1
                steps.append((large, now))
                if now > limit():
                    break
        correct = int((predicted == self.truth[images]).sum())
        return used, int((predicted >= 0).sum()) // self.batch, correct, now

    def _gather(self, indices):
        """The images with these indices as a new mini-batch in pinned memory."""
        self.buffers = getattr(self, "buffers", None) or [self.images[0].clone().pin_memory() for _ in range(2)]
        self.buffers.reverse()                                           # the GPU may still read the other one
        return torch.index_select(self.pool, 0, torch.from_numpy(indices), out=self.buffers[0])


class Table:
    """A CSV file that is written line by line."""

    def __init__(self, path, *header, append=False):
        self.file = open(path, "a" if append else "w", newline="", buffering=1)
        self.writer = csv.writer(self.file, lineterminator="\n")
        if not append:
            self.add(*header)

    def add(self, *row):
        self.writer.writerow(row)


class Experiment:
    """All measurements for one trained network."""

    def __init__(self, server, rates, args):
        self.server, self.args, self.out = server, args, args.out
        self.names = [str(rate) for rate in rates]
        self.plan_columns = [f"n_{name}" for name in self.names]
        self.rng = np.random.default_rng(0)

    def shuffled(self, items):
        """Random order, so that a slow phase of the machine does not hit one sub-model only."""
        return [items[i] for i in self.rng.permutation(len(items))]

    def measure_models(self):
        """Forward time, accuracy and wall-clock time of every sub-model alone."""
        server, indices = self.server, range(len(self.names))
        table = Table(self.out / "model.csv", "repeat", "batches", "rate", "forward_ms", "correct")
        per_batch = {i: [] for i in indices}
        loads = [200] if self.args.no_forward else self.args.loads
        for repeat in range(self.args.repeats):
            for n, i in self.shuffled([(n, i) for n in loads for i in indices]):
                milliseconds, correct = server.forward_time(server.alone(i, n))
                table.add(repeat, n, self.names[i], f"{milliseconds:.4f}", correct)
                per_batch[i].append(milliseconds / n)
        n_test = len(server.images)
        right = [server.forward_time(server.alone(i, n_test))[1] for i in indices]
        wall = [[server.serve(server.alone(i, 200), 1e9)[2] / 200 for _ in range(5)] for i in indices]
        return dict(accuracy=[r / (n_test * server.batch) for r in right],
                    forward_s=[float(np.mean(per_batch[i])) / 1000 for i in indices],
                    wall_s=[float(np.median(w)) for w in wall])

    def measure_schedule(self, accuracy, forward_s):
        """Forward time of the plans of the scheduler."""
        table = Table(self.out / "schedule.csv", "repeat", "batches", *self.plan_columns, "forward_ms", "correct",
                      "calculated_s")
        for repeat in range(self.args.repeats):
            for n in self.shuffled(self.args.loads):
                plan = schedule(accuracy, forward_s, n, self.args.budget)[0]
                milliseconds, correct = self.server.forward_time(plan)
                table.add(repeat, n, *plan, f"{milliseconds:.4f}", correct, f"{plan @ np.array(forward_s):.4f}")

    def measure_budget(self, accuracy, wall_s):
        """Effective accuracy of every method with a real time budget."""
        server, budget = self.server, self.args.budget
        table = Table(self.out / "budget.csv", "repeat", "batches", "method", *self.plan_columns, "done", "correct",
                      "wall_s", "effective_accuracy", "calculated", "end_utc", append=bool(self.args.add))
        methods = self.args.add or [*self.names, "scheduler", "online", "image"]
        by_image = ImageScheduler(*server.calibrate(), wall_s)
        for repeat in range(self.args.repeats):
            for n, method in self.shuffled([(n, method) for n in self.args.loads for method in methods]):
                if method == "online":
                    plan, done, correct, seconds = server.serve_online(accuracy, wall_s, n, budget)
                    calculated = schedule(accuracy, wall_s, n, budget)[1]
                elif method == "image":
                    plan, done, correct, seconds = server.serve_by_image(by_image, n, budget)
                    calculated = by_image.plan(n, budget)[1]
                else:
                    if method == "scheduler":
                        plan = schedule(accuracy, wall_s, n, budget)[0]
                    else:
                        plan = server.alone(self.names.index(method), n)
                    done, correct, seconds = server.serve(plan, budget)
                    calculated = effective_accuracy(plan, accuracy, wall_s, n, budget)
                table.add(repeat, n, method, *plan, done, correct, f"{seconds:.4f}",
                          f"{correct / (n * server.batch):.6f}", f"{calculated:.6f}",
                          time.strftime("%FT%TZ", time.gmtime()))
        return by_image.sampled_curves()


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="folder written by src.train")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--checkpoint", default="last", choices=["last", "best_on_test"])
    parser.add_argument("--budget", type=float, default=8.0, help="time budget of a request in seconds")
    parser.add_argument("--batch", type=int, default=32, help="images per mini-batch")
    parser.add_argument("--loads", type=int, nargs="+", default=LOADS, help="sizes of the requests, in mini-batches")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-forward", action="store_true", help="skip schedule.csv and shorten model.csv")
    parser.add_argument("--only-budget", action="store_true",
                        help="measure budget.csv again, with the accuracy and the times in info.json")
    parser.add_argument("--add", nargs="+", metavar="METHOD",
                        help="with --only-budget: measure only these methods and add them to budget.csv")
    return parser.parse_args()


def main():
    args = parse_arguments()
    args.out.mkdir(parents=True, exist_ok=True)
    model, state = load_run(args.run, args.checkpoint)
    config = state["config"]
    images, labels, _ = test_tensors(load_dataset(config["dataset"], "test"))
    server = Server(model, images, labels, len(config["rates"]), args.batch)
    server.warm_up()
    experiment = Experiment(server, config["rates"], args)

    info_file = args.out / "info.json"
    if args.add and not args.only_budget:
        raise SystemExit("--add needs --only-budget")
    if args.only_budget:
        info = json.loads(info_file.read_text())
        same = (Path(info["run"]).name, info["checkpoint"], info["budget_s"], info["batch"])
        if same != (args.run.name, args.checkpoint, args.budget, args.batch):
            raise SystemExit(f"{info_file} belongs to another measurement: {same}")
    else:
        measured = experiment.measure_models()
        if not args.no_forward:
            experiment.measure_schedule(measured["accuracy"], measured["forward_s"])
        info = dict(checkpoint=args.checkpoint, epoch=state["epoch"], run=str(args.run), budget_s=args.budget,
                    batch=args.batch, rates=config["rates"], **measured, repeats=args.repeats,
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
    info["curves"] = experiment.measure_budget(info["accuracy"], info["wall_s"])
    info_file.write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
