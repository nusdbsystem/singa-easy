"""The schedulers against brute force and in simulated requests. No GPU needed: python -m unittest discover tests"""
import unittest

import numpy as np

from src.scheduler import ImageScheduler, OnlineScheduler, effective_accuracy, schedule

ACCURACY, TIMES, BUDGET = [.867, .866, .848, .8375], [.0258, .0186, .0122, .0072], 8.0


def brute_force(p, t, n, budget):
    """Try all n0, n1, n2; the smallest sub-model takes what still fits."""
    n0, n1, n2 = np.meshgrid(*[np.arange(n + 1)] * 3, indexing="ij", sparse=True)
    used = n0 * t[0] + n1 * t[1] + n2 * t[2]
    n3 = np.minimum(n - n0 - n1 - n2, np.floor((budget + 1e-9 - used) / t[3]))
    value = np.where((n3 >= 0) & (used <= budget + 1e-9), n0 * p[0] + n1 * p[1] + n2 * p[2] + n3 * p[3], -1)
    return value.max() / n


def simulate(accuracy, planned, real, n, rng=None, jitter=0.0):
    """Effective accuracy of the online scheduler if a mini-batch takes `real` instead of `planned` seconds."""
    scheduler, now, correct = OnlineScheduler(accuracy, planned, n, BUDGET), 0.0, 0.0
    for _ in range(n):
        i = scheduler.next(now)
        seconds = real[i] * (1 + jitter * rng.standard_normal() if jitter else 1)
        now += seconds
        if now > BUDGET:
            break
        correct += accuracy[i]
        scheduler.done(i, seconds)
    return correct / n


def random_models(rng, fast, slow):
    return np.sort(rng.uniform(.5, .95, 4))[::-1], np.sort(rng.uniform(fast, slow, 4))[::-1]


class Schedule(unittest.TestCase):
    def test_is_optimal(self):
        rng = np.random.default_rng(0)
        for _ in range(60):
            (p, t), n = random_models(rng, .05, .5), int(rng.integers(5, 60))
            budget = float(rng.uniform(.8 * n * t[3], 1.1 * n * t[0]))
            plan, value = schedule(p, t, n, budget)
            if n * t[3] < budget:
                self.assertLessEqual(plan @ t, budget + 1e-9)
                self.assertAlmostEqual(value, brute_force(p, t, n, budget), places=6)

    def test_uses_the_full_network_if_there_is_time(self):
        self.assertEqual(schedule(ACCURACY, TIMES, 100, BUDGET)[0].tolist(), [100, 0, 0, 0])


class Online(unittest.TestCase):
    def test_is_close_to_the_optimum_if_the_times_are_exact(self):
        rng = np.random.default_rng(0)
        for _ in range(60):
            p, t = random_models(rng, .004, .03)
            for n in (50, 320, 500, 800, 1100, 1500):
                self.assertGreater(simulate(p, t, t, n), schedule(p, t, n, BUDGET)[1] - .012)

    def test_follows_the_speed_of_the_machine(self):
        """Over the best single sub-model in the mean, although the machine is up to 10 % slower than planned."""
        rng = np.random.default_rng(0)
        for factor in (.95, 1.0, 1.05, 1.10):
            real, gain = np.array(TIMES) * factor, []
            for n in range(330, 1050, 40):
                single = [effective_accuracy([n * (i == j) for j in range(4)], ACCURACY, real, n, BUDGET)
                          for i in range(4)]
                gain.append(simulate(ACCURACY, TIMES, real, n, rng, .03) - max(single))
            self.assertGreater(np.mean(gain), 0)
            self.assertGreater(min(gain), -.01)


class ByImage(unittest.TestCase):
    """Calibration images whose confidence says how likely the small sub-model is right."""

    def setUp(self):
        rng = np.random.default_rng(0)
        certain = rng.uniform(.5, 1, 4000)
        small = rng.random(4000) < certain
        large = small | (rng.random(4000) < .6)
        self.correct = np.stack([large, small])
        self.scheduler = ImageScheduler(np.stack([np.full(4000, .9), certain]), self.correct, [.03, .005])

    def test_enough_time_or_far_too_little(self):
        self.assertEqual(self.scheduler.plan(100, BUDGET)[0], None)
        self.assertEqual(self.scheduler.plan(5000, BUDGET)[0], None)

    def test_better_than_scheduling_by_request(self):
        for n in (400, 600, 900):
            pair, expected = self.scheduler.plan(n, BUDGET)
            self.assertEqual(pair, (0, 1))
            self.assertGreater(expected, schedule(self.scheduler.accuracy, [.03, .005], n, BUDGET)[1] + .005)

    def test_curve(self):
        """No image corrected: the small sub-model; all corrected: the large one."""
        curve = self.scheduler.curves[0, 1]
        self.assertAlmostEqual(curve[0], self.correct[1].mean())
        self.assertAlmostEqual(curve[-1], self.correct[0].mean())


if __name__ == "__main__":
    unittest.main()
