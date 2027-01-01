"""Schedulers: which sub-models answer a request of N mini-batches within the time budget B?

    maximise    sum_i n_i * p_i / N
    subject to  sum_i n_i * t_i <= B,  sum_i n_i <= N,  n_i >= 0 and integer

n_i is the number of mini-batches for sub-model i, p_i its accuracy and t_i its time per mini-batch. Sub-models are
ordered from the full model (index 0) to the smallest one. The objective is the effective accuracy: the share of all
images of the request that are answered correctly within the budget.
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def schedule(accuracy, times, n_batches, budget):
    """Solve the problem once for the whole request, exactly (integer solver HiGHS).

    Returns the plan, i.e. the number of mini-batches of every sub-model, and its effective accuracy.
    """
    p, t = np.asarray(accuracy, float), np.asarray(times, float)
    plan = np.zeros(len(p), dtype=int)
    if n_batches * t[np.argmax(p)] <= budget:          # the most accurate sub-model is fast enough
        plan[np.argmax(p)] = n_batches
    elif n_batches * t.min() >= budget:                # even the fastest one is too slow
        plan[np.argmin(t)] = n_batches
    else:
        limits = LinearConstraint(np.vstack([np.ones(len(p)), t]), -np.inf, [n_batches, budget])
        result = milp(-p, integrality=np.ones(len(p)), bounds=Bounds(0, n_batches), constraints=limits,
                      options={"mip_rel_gap": 0.0})
        if not result.success:
            raise RuntimeError(f"scheduler: {result.message}")
        plan = np.rint(result.x).astype(int)
        if plan.sum() > n_batches or plan @ t > budget + 1e-9:
            raise RuntimeError(f"scheduler: infeasible plan {plan}")
    return plan, effective_accuracy(plan, p, t, n_batches, budget)


def effective_accuracy(plan, accuracy, times, n_batches, budget):
    """Effective accuracy of a plan that runs in the order of the sub-models; late mini-batches count as wrong."""
    left, correct = budget + 1e-9, 0.0
    for n, p, t in zip(plan, accuracy, times):
        done = min(int(n), int(left / t))
        correct += done * p
        left -= done * t
        if done < n:
            break
    return correct / n_batches


class OnlineScheduler:
    """The same problem, solved again before every mini-batch, so that the plan follows the real speed of the GPU.

    1. A factor c corrects the times t_i with those measured in this request: c = (1 - alpha) c + alpha measured / t_i.
    2. The plan is computed for the remaining mini-batches and the remaining time, less a small reserve.
    3. Small sub-models run first, so that large ones are left at the end and can still be replaced by small ones.

    An optimal plan uses at most two sub-models, because there are two constraints. So it is enough to try all pairs,
    which takes about 10 microseconds.

        scheduler = OnlineScheduler(accuracy, times, n_batches, budget)
        for batch in request:
            i = scheduler.next(seconds since the start of the request)
            ... run sub-model i ...
            scheduler.done(i, seconds of this mini-batch)
    """

    def __init__(self, accuracy, times, n_batches, budget, alpha=0.1, reserve=0.005):
        self.p = [float(p) for p in accuracy]
        self.t = [float(t) for t in times]
        self.left = int(n_batches)
        self.reserve = reserve
        self.end = budget * (1 - reserve)
        self.alpha = alpha
        self.c = 1.0
        models = range(len(self.p))
        self.fastest = min(models, key=self.t.__getitem__)
        self.pairs = [(i, j) for i in models for j in models if self.t[i] > self.t[j] and self.p[i] > self.p[j]]

    def next(self, now, budget=None):
        """The sub-model for the next mini-batch, `now` seconds after the start of the request.

        budget    the new time budget, if it has changed
        """
        if budget is not None:
            self.end = budget * (1 - self.reserve)
        n, time = self.left, (self.end - now) / self.c
        best, choice = -1.0, self.fastest
        for i, (p, t) in enumerate(zip(self.p, self.t)):      # one sub-model only; what does not fit is dropped
            n_i = min(n, int(time / t))
            if n_i > 0 and n_i * p > best:
                best, choice = n_i * p, i
        for i, j in self.pairs:                               # n_i mini-batches on the larger one, the rest on j
            n_i = int((time - n * self.t[j]) / (self.t[i] - self.t[j]))
            if 0 < n_i < n:
                value = n_i * self.p[i] + (n - n_i) * self.p[j]
                if value > best:
                    best, choice = value, j
        return choice

    def done(self, i, seconds):
        """Report that a mini-batch on sub-model i took `seconds`."""
        self.left -= 1
        self.c += self.alpha * (seconds / self.t[i] - self.c)


class ImageScheduler:
    """Scheduling by image: a small sub-model answers everything, a large one corrects the least certain answers.

    The schedulers above treat all images alike. This one runs a draft sub-model j on the whole request first and then,
    until the budget is used up, a refining sub-model i on the images with the lowest confidence of j. Every image has
    an answer after the first pass, so a slow machine costs corrections and not answers.

    Which pair (i, j) is best for a request is read from curves measured on calibration images: the accuracy after the
    share s of the least certain images has been corrected. If no pair is better than the plan of the online
    scheduler, `plan` says so and the request is served with that one.

    confidence, correct    arrays [sub-model, calibration image]: highest probability; 1 if the answer is right
    times                  seconds per mini-batch of every sub-model
    """

    def __init__(self, confidence, correct, times, reserve=0.005):
        correct = np.asarray(correct, float)
        self.accuracy, self.times, self.reserve = correct.mean(1), np.asarray(times, float), reserve
        self.curves = {}
        for j, certain in enumerate(np.asarray(confidence)):
            order = np.argsort(certain, kind="stable")
            for i in range(len(correct)):
                if self.times[i] > self.times[j]:
                    gain = np.cumsum((correct[i] - correct[j])[order]) / len(order)
                    self.curves[i, j] = self.accuracy[j] + np.concatenate([[0.0], gain])

    def sampled_curves(self, points=101):
        """The curves in short form, {"i,j": accuracies}, for a file or the web page."""
        shares = np.linspace(0, 1, points)
        return {f"{i},{j}": np.interp(shares, np.linspace(0, 1, len(curve)), curve).round(5).tolist()
                for (i, j), curve in self.curves.items()}

    def corrected_share(self, i, j, n_batches, budget):
        """Share of the images that sub-model i can correct after sub-model j has answered all; None if j is too slow."""
        left = budget * (1 - self.reserve) - n_batches * self.times[j]
        return None if left < 0 else min(1.0, left / (n_batches * self.times[i]))

    def plan(self, n_batches, budget):
        """((i, j), expected effective accuracy). The pair is None if the online scheduler is expected to be better."""
        best = None, schedule(self.accuracy, self.times, n_batches, budget * (1 - self.reserve))[1]
        for (i, j), curve in self.curves.items():
            share = self.corrected_share(i, j, n_batches, budget)
            if share is not None:
                value = float(curve[int(share * (len(curve) - 1))])
                if value > best[1]:
                    best = (i, j), value
        return best
