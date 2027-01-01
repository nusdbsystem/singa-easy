"""The web page: its scheduler must decide like the one in Python. Needs Node.js, otherwise the test is skipped."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np

from src.scheduler import ImageScheduler, OnlineScheduler, schedule

PAGE = Path(__file__).resolve().parents[1] / "docs"
SCRIPT = """
import {{ readFileSync }} from "node:fs";
const {{ OnlineScheduler, choosePair }} = await import("data:text/javascript," + encodeURIComponent(readFileSync({file}, "utf8")));
const cases = JSON.parse(readFileSync(0, "utf8"));
if (cases[0].curves) console.log(JSON.stringify(cases.map(network => choosePair(network, network.batches, network.budget))));
else console.log(JSON.stringify(cases.map(({{ accuracy, seconds, batches, budget, measured }}) => {{
  const scheduler = new OnlineScheduler(accuracy, seconds, batches, budget), choices = [];
  let now = 0;
  for (const factor of measured) {{
    const i = scheduler.next(now), took = seconds[i] * factor;
    choices.push(i);
    scheduler.done(i, took);
    now += took;
  }}
  return choices;
}})));
"""


def in_browser(cases):
    script = SCRIPT.format(file=json.dumps(str(PAGE / "app/scheduler.js")))
    answer = subprocess.run(["node", "--input-type=module", "-e", script], input=json.dumps(cases), text=True,
                            capture_output=True, check=True)
    return json.loads(answer.stdout)


class Page(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_scheduling_by_image(self):
        """The page may choose another pair of sub-models than Python only if both are equally good."""
        rng = np.random.default_rng(1)
        schedulers, cases = [], []
        for _ in range(60):
            models, times = 3, np.sort(rng.uniform(0.005, 0.05, 3))[::-1]
            confidence = rng.uniform(0.5, 1, (models, 500))
            correct = rng.uniform(size=(models, 500)) < confidence ** rng.uniform(0.2, 1, (models, 1))
            scheduler, n = ImageScheduler(confidence, correct, times), int(rng.integers(100, 500))
            schedulers.append(scheduler)
            cases.append(dict(accuracy=scheduler.accuracy.tolist(), seconds=times.tolist(), rates=[1, 2, 3], batches=n,
                              curves=scheduler.sampled_curves(501), budget=float(n * rng.uniform(times[-1], times[0]))))
        pairs = in_browser(cases)
        self.assertGreater(sum(pair is not None for pair in pairs), 20)
        for scheduler, case, pair in zip(schedulers, cases, pairs):
            n, budget = case["batches"], case["budget"]
            _, best = scheduler.plan(n, budget)
            if pair is None:
                value = schedule(case["accuracy"], case["seconds"], n, 0.995 * budget)[1]
            else:
                curve = scheduler.curves[tuple(pair)]
                value = curve[int(scheduler.corrected_share(*pair, n, budget) * (len(curve) - 1))]
            self.assertAlmostEqual(value, best, delta=0.01)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_scheduler_in_the_browser(self):
        rng = np.random.default_rng(0)
        cases = []
        for _ in range(200):
            n, models = int(rng.integers(5, 300)), int(rng.integers(2, 6))
            seconds = np.sort(rng.uniform(0.002, 0.05, models))[::-1]
            cases.append(dict(accuracy=np.sort(rng.uniform(0.5, 1, models))[::-1].tolist(), seconds=seconds.tolist(),
                              batches=n, budget=float(n * rng.uniform(0.7 * seconds[-1], 1.2 * seconds[0])),
                              measured=(rng.uniform(0.8, 1.4) * rng.uniform(0.95, 1.05, n)).tolist()))
        for case, expected in zip(cases, in_browser(cases)):
            scheduler = OnlineScheduler(case["accuracy"], case["seconds"], case["batches"], case["budget"])
            choices, now = [], 0.0
            for factor in case["measured"]:
                i = scheduler.next(now)
                took = case["seconds"][i] * factor
                choices.append(i)
                scheduler.done(i, took)
                now += took
            self.assertEqual(choices, expected)

    def test_files_of_the_recorded_answers(self):
        data = json.loads((PAGE / "app/data.json").read_text())
        for example in data["xray"] + data["detection"]:
            self.assertTrue((PAGE / example["image"]).exists(), example["image"])
        self.assertIn(data["run"], data["networks"])
        for example in data["xray"]:
            self.assertEqual([answer["rate"] for answer in example["answers"]], data["rates"])


if __name__ == "__main__":
    unittest.main()
