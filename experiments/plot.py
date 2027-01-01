"""Tables and figures from the measurements: python experiments/plot.py

The output folder is experiments/results/summary:
  table3.csv      accuracy and time of every sub-model
  serving.*       time and throughput of the sub-models and of the scheduler, forward pass only
  plan.*          mini-batches that the scheduler gives to every sub-model
  budget.*        effective accuracy with a real time budget
  gain.*          online scheduler and scheduling by image minus the best single sub-model of every request size
  schedule.*      share of the sub-models that the online scheduler used
  budget.csv      the numbers behind the last three figures; summary.csv: their means
  scalability.*   tuning on several workers, serving on several GPUs
  explain.*       Grad-CAM, LIME and object detection for the pictures of the web page
"""
import base64
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

RESULTS = Path(__file__).parent / "results"
OUT = RESULTS / "summary"
PAGE = Path(__file__).resolve().parents[1] / "docs"
RUNS = {"xray_paper": "Trained from scratch", "xray_pretrained": "From ImageNet weights",
        "xray_wide": "Wider slice rates"}

COLOR = {"1.0": "#257de0", "0.75": "#f47230", "0.5": "#00b894", "0.25": "#f2a600", "0.125": "#d6336c",
         "scheduler": "#6a4ce2", "image": "#1b1b1b"}
MARKER = {"1.0": "o", "0.75": ">", "0.5": "s", "0.25": "x", "0.125": "^", "scheduler": "*", "image": "D"}
FILL = {"1.0": "#6ab7ff", "0.75": "#f4a261", "0.5": "#8ed081", "0.25": "#f4e66a", "0.125": "#f5a3bd"}
HATCH = {"1.0": "//", "0.75": "\\\\", "0.5": "xx", "0.25": "..", "0.125": "--"}
RATES = list(FILL)
NAME = {"scheduler": "Scheduler", "image": "Scheduling by image"}

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": "#dddddd", "grid.linewidth": .5, "xtick.major.size": 0,
    "ytick.major.size": 0, "savefig.bbox": "tight", "savefig.pad_inches": .02})
XLABEL = "Images in one request (thousand)"


# ------------------------------------------------------------------------------------------------ reading and writing
def read_csv(path):
    with open(path) as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text())


def write_table(name, header, rows):
    with open(OUT / name, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"\n{name}")
    for row in [header, *rows]:
        print(" ".join(f"{str(value):>12.12}" for value in row))


def save(figure, name):
    """PDF for a paper and PNG for the web; without a time stamp, so that the same data give the same file."""
    figure.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(figure)


# ------------------------------------------------------------------------------------------------ parts of the figures
def name_of(key):
    return NAME.get(key) or f"Slice rate {float(key):g}"


def draw_line(axis, x, y, key):
    main = key in NAME
    axis.plot(x, y, color=COLOR[key], marker=MARKER[key], ms={"scheduler": 5, "image": 2.6}.get(key, 3), lw=1.5 if main else 1.1,
              label=name_of(key), zorder=4 if main else 3)


def draw_stack(axis, thousands, parts, ticks):
    """Stacked bars, one per request size; parts: {slice rate: heights}."""
    positions, bottom = np.arange(len(thousands)), np.zeros(len(thousands))
    for rate, heights in parts.items():
        axis.bar(positions, heights, .78, bottom=bottom, color=FILL[rate], hatch=HATCH[rate], edgecolor="black",
                 lw=.45, label=name_of(rate))
        bottom += heights
    step = max(1, len(thousands) // ticks)
    axis.set_xticks(positions[::step], [f"{x:.2g}" for x in thousands[::step]])
    axis.grid(axis="x", visible=False)


def legend_above(figure, axes, columns):
    """One legend for all panels, without duplicates."""
    entries = {}
    for axis in axes:
        for handle, label in zip(*axis.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    # the slice rates from large to small, then the schedulers
    order = sorted(entries, key=lambda label: -float(label.split()[-1]) if label.startswith("Slice rate") else 0)
    figure.legend([entries[label] for label in order], order, loc="lower center", bbox_to_anchor=(.5, .97), ncol=columns,
                  frameon=False, handlelength=1.8, columnspacing=1.2)


# ------------------------------------------------------------------------------------------------ tables and figures
def table_of_sub_models(runs):
    rows = []
    for run in runs:
        log, info = read_csv(RESULTS / run / "log.csv"), read_json(RESULTS / f"serving_{run}/info.json")
        config = read_json(RESULTS / run / "config.json")
        if len(log) != config["epochs"] or info["epoch"] != config["epochs"] - 1:
            raise SystemExit(f"{run}: the training or the serving test is not complete")
        for i, rate in enumerate(config["rates"]):
            rows.append([run, info["batch"], rate, f"{100 * float(log[-1][f'test_acc_{rate}']):.2f}",
                         f"{1000 * info['forward_s'][i]:.2f}", f"{1000 * info['wall_s'][i]:.2f}"])
    write_table("table3.csv", ["run", "batch", "rate", "accuracy", "forward_ms", "wall_ms"], rows)


def figures_of_forward_time(run="xray_paper"):
    source = RESULTS / f"serving_{run}"
    info, plans = read_json(source / "info.json"), {int(row["batches"]): row for row in read_csv(source / "schedule.csv")}
    budget, rates = info["budget_s"], [str(rate) for rate in info["rates"]]
    seconds = {(row["rate"], int(row["batches"])): float(row["forward_ms"]) / 1000
               for row in read_csv(source / "model.csv")}
    seconds |= {("scheduler", n): float(row["forward_ms"]) / 1000 for n, row in plans.items()}
    batches = np.array(sorted(plans))
    thousands = batches * info["batch"] / 1000

    figure, axes = plt.subplots(1, 3, figsize=(7.0, 1.75))
    for key in [*rates, "scheduler"]:
        s = np.array([seconds[key, n] for n in batches])
        if key != "scheduler":
            draw_line(axes[0], thousands, 1000 * s / batches, key)
        draw_line(axes[1], thousands, batches / s, key)
        draw_line(axes[2], thousands, s, key)
    titles = ["(a) Inference time", "(b) Throughput", f"(c) Total time (dashed: {budget:g} s budget)"]
    for axis, title, label in zip(axes, titles, ["ms per mini-batch", "Mini-batches / s", "Seconds"]):
        axis.set(title=title, ylabel=label, xlabel=XLABEL, xlim=(0, 1.02 * thousands[-1]))
        axis.set_ylim(0)
    axes[2].set_ylim(0, 2.6 * budget)
    axes[2].axhline(budget, color="black", lw=.9, ls="--")
    figure.tight_layout(w_pad=1)
    legend_above(figure, axes, 5)
    save(figure, "serving")

    figure, axis = plt.subplots(figsize=(4.6, 1.75))
    draw_stack(axis, thousands, {rate: [int(plans[n][f"n_{rate}"]) for n in batches] for rate in rates}, ticks=8)
    axis.set(xlabel=XLABEL, ylabel="Mini-batches")
    axis.legend(frameon=False, loc="upper left")
    figure.tight_layout()
    save(figure, "plan")


class BudgetTest:
    """The measurements with a real time budget for one network."""

    def __init__(self, run):
        source = RESULTS / f"serving_{run}"
        self.run, self.info = run, read_json(source / "info.json")
        self.rates = [str(rate) for rate in self.info["rates"]]
        rows = {(row["method"], int(row["batches"])): row for row in read_csv(source / "budget.csv")}
        # requests below 100 mini-batches contain only a part of the test images
        self.batches = np.array(sorted({n for _, n in rows if n >= 100}))
        self.images = self.batches * self.info["batch"]
        self.accuracy = {name: 100 * np.array([float(rows[method, n]["effective_accuracy"]) for n in self.batches])
                         for name, method in [*zip(self.rates, self.rates), ("scheduler", "online"), ("image", "image")]}
        self.best = np.max([self.accuracy[rate] for rate in self.rates], axis=0)
        self.gain = {name: self.accuracy[name] - self.best for name in NAME}
        self.share = {rate: np.array([100 * int(rows["online", n][f"n_{rate}"]) / n for n in self.batches])
                      for rate in self.rates}
        # by image: a small sub-model answers everything, and a larger one corrects a part of it
        self.corrected = {rate: np.zeros(len(self.batches)) for rate in self.rates[:-1]}
        for k, n in enumerate(self.batches):
            used = [int(rows["image", n][f"n_{rate}"]) for rate in self.rates]
            if sum(used) > n:
                larger = next(i for i, count in enumerate(used) if count)
                self.corrected[self.rates[larger]][k] = 100 * used[larger] / n
        seconds = self.info["wall_s"]
        # sizes for which the full network is too slow and the smallest sub-model is not
        self.mixed = (self.batches * seconds[0] > self.info["budget_s"]) & \
                     (self.batches * seconds[-1] < self.info["budget_s"])

    @staticmethod
    def exists(run):
        file = RESULTS / f"serving_{run}/budget.csv"
        return file.exists() and any(row["method"] == "image" for row in read_csv(file))


def figures_of_budget(tests):
    panels = {}
    for name, height in (("budget", 1.75), ("gain", 1.55), ("schedule", 1.55)):
        panels[name] = plt.subplots(1, len(tests), figsize=(min(7.0, 1 + 2.6 * len(tests)), height), sharey=True,
                                    squeeze=False)
    for k, test in enumerate(tests):
        thousands = test.images / 1000
        accuracy, gain, share = (panels[name][1][0, k] for name in panels)
        for key in [*test.rates, "scheduler"]:
            draw_line(accuracy, thousands, test.accuracy[key], key)
        for key in NAME:
            draw_line(gain, thousands, test.gain[key], key)
        gain.axhline(0, color="black", lw=.8)
        draw_stack(share, thousands, test.share, ticks=5)
        for axis in (accuracy, gain):
            axis.set_xlim(0, 1.02 * thousands[-1])
        for axis, label in ((accuracy, "Effective accuracy (%)"), (gain, "Gain (points)"), (share, "Mini-batches (%)")):
            axis.set(title=f"({'abc'[k]}) {RUNS[test.run]}", xlabel=XLABEL)
            if k == 0:
                axis.set_ylabel(label)
        accuracy.set_ylim(0, 100)
        share.set_ylim(0, 100)
    for name, (figure, axes) in panels.items():
        figure.tight_layout(w_pad=1)
        legend_above(figure, axes[0], 7)
        save(figure, name)


def figure_of_corrections(tests):
    """Accuracy after a part of the images has been corrected by the full network: the least certain first, or any."""
    figure, axes = plt.subplots(1, len(tests), figsize=(min(7.0, 1 + 2.6 * len(tests)), 1.7), squeeze=False)
    for k, (axis, test) in enumerate(zip(axes[0], tests)):
        accuracy, small = 100 * np.array(test.info["accuracy"]), len(test.rates) - 1
        curve = 100 * np.array(test.info["curves"][f"0,{small}"])
        share = np.linspace(0, 100, len(curve))
        axis.plot(share, curve, color=COLOR["image"], lw=1.6, label="Least certain images first")
        axis.plot([0, 100], accuracy[[small, 0]], "--", color="#8a8a8a", lw=1.3, label="Any images")
        axis.set(title=f"({'abc'[k]}) {RUNS[test.run]}", xlabel="Corrected images (%)", xlim=(0, 100))
    axes[0, 0].set_ylabel("Accuracy (%)")
    figure.tight_layout(w_pad=1)
    legend_above(figure, axes[0], 2)
    save(figure, "corrections")


def figure_of_corrected_share(tests):
    """How many images the larger sub-model corrected in the measured requests."""
    figure, axes = plt.subplots(1, len(tests), figsize=(min(7.0, 1 + 2.6 * len(tests)), 1.55), sharey=True, squeeze=False)
    for k, (axis, test) in enumerate(zip(axes[0], tests)):
        draw_stack(axis, test.images / 1000, {rate: part for rate, part in test.corrected.items() if part.any()}, ticks=5)
        axis.set(title=f"({'abc'[k]}) {RUNS[test.run]}", xlabel=XLABEL, ylim=(0, 100))
    axes[0, 0].set_ylabel("Corrected (%)")
    figure.tight_layout(w_pad=1)
    legend_above(figure, axes[0], 5)
    save(figure, "corrected_share")


def tables_of_budget(tests):
    detail, summary = [], []
    for test in tests:
        def of_rates(chosen):
            return [f"{test.accuracy[rate][chosen].mean():.2f}" if rate in test.rates else "" for rate in RATES]
        for i, images in enumerate(test.images):
            detail.append([test.run, images, *of_rates([i]), *[f"{test.accuracy[name][i]:.2f}" for name in NAME],
                           *[f"{test.gain[name][i]:+.2f}" for name in NAME]])
        for sizes, chosen in (("all", test.batches > 0), ("mixed", test.mixed)):
            row = [test.run, sizes, chosen.sum(), f"{test.best[chosen].mean():.2f}"]
            for name in NAME:
                gain = test.gain[name][chosen]
                row += [f"{test.accuracy[name][chosen].mean():.2f}", f"{gain.mean():+.2f}", f"{gain.min():+.2f}",
                        f"{gain.max():+.2f}"]
            summary.append(row + of_rates(chosen))
    single = [f"rate_{rate}" for rate in RATES]
    write_table("budget.csv", ["run", "images", *single, "scheduler", "by_image", "gain_scheduler", "gain_by_image"], detail)
    columns = [f"{name}_{value}" for name in ("scheduler", "by_image") for value in ("mean", "gain", "gain_min", "gain_max")]
    write_table("summary.csv", ["run", "requests", "sizes", "best_single", *columns, *single], summary)


def figure_of_scalability():
    rows = read_csv(OUT / "scalability_training.csv")
    workers, seconds = [row["workers"] for row in rows], np.array([float(row["seconds"]) for row in rows])
    figure, axis = plt.subplots(figsize=(3.4, 1.65))
    bars = axis.bar(workers, seconds, .62, color="#b9a7ee", hatch="//", edgecolor="black", lw=.45)
    axis.bar_label(bars, [f"{seconds[0] / s:.1f}×" for s in seconds], padding=1, fontsize=7)
    axis.set(xlabel="Workers", ylabel="Seconds", ylim=(0, 1.15 * seconds[0]))
    axis.grid(axis="x", visible=False)
    figure.tight_layout()
    save(figure, "scalability")


def figure_of_several_models():
    rows = read_csv(OUT / "scalability_serving.csv")
    figure, axis = plt.subplots(figsize=(3.6, 1.75))
    for count, color, marker in (("1", "#257de0", "o"), ("2", "#6a4ce2", "*")):
        chosen = [row for row in rows if row["gpus"] == count]
        axis.plot([int(row["images"]) / 1000 for row in chosen], [100 * float(row["effective_accuracy"]) for row in chosen],
                  color=color, marker=marker, ms=5 if marker == "*" else 3, lw=1.3, label=f"{count} worker" + "s" * (count != "1"))
    axis.set(xlabel=XLABEL, ylabel="Effective accuracy (%)", ylim=(0, 100))
    axis.set_xlim(0)
    axis.legend(frameon=False, loc="lower left")
    figure.tight_layout()
    save(figure, "several_models")


def figure_of_baselines():
    """Effective accuracy over the load for the other systems and ours: (a) the whole range, (b) its upper part."""
    rows = read_csv(OUT / "baselines.csv")
    loads = np.array(sorted({int(row["images_per_second"]) for row in rows})) / 1000
    accuracy = {name: np.array([100 * float(row["effective_accuracy"]) for row in rows if row["method"] == name])
                for name in dict.fromkeys(row["method"] for row in rows)}
    accuracy["fixed"] = np.max([accuracy[name] for name in accuracy if name.startswith("rate_")], axis=0)
    switching = max((name for name in accuracy if name.startswith("switching")), key=lambda name: accuracy[name].mean())
    others = (("clipper", "Clipper", "#e8743b", "s", "-"), ("clipper_time", "Clipper, late = wrong", "#e8743b", "s", "--"),
              (switching, "Model-Switching", "#2f9e77", "^", "-"), ("fixed", "Best fixed sub-model", "#8a8a8a", "", ":"))
    figure, axes = plt.subplots(1, 2, figsize=(6.6, 1.8))
    for axis in axes:
        for name, label, color, marker, style in others:
            axis.plot(loads, accuracy[name], style, color=color, marker=marker, ms=3, lw=1.5, label=label)
        draw_line(axis, loads, accuracy["scheduler"], "scheduler")
        draw_line(axis, loads, accuracy["by_image"], "image")
        axis.set(xlabel="Arriving images per second (thousand)", xlim=(0, loads[-1] + .3))
    axes[0].set(title="(a) Whole range", ylabel="Effective accuracy (%)", ylim=(0, 100))
    axes[1].set(title="(b) Upper part of (a)", ylim=(65, 95))
    figure.tight_layout(w_pad=1.5)
    legend_above(figure, axes[:1], 3)
    save(figure, "baselines")


def central_square(picture):
    """The part of an X-ray that the network sees."""
    side = min(picture.size) * 224 / 256
    x, y = (picture.width - side) / 2, (picture.height - side) / 2
    return picture.crop((int(x), int(y), int(x + side), int(y + side))).resize((448, 448))


def draw_objects(axis, picture, objects):
    """Boxes around the objects; every kind of object is named once."""
    axis.imshow(picture)
    labels, named = sorted({item["label"] for item in objects}), set()
    for item in objects:
        left, top, right, bottom = np.array(item["box"]) * [*picture.size, *picture.size]
        color = ["#ffd60a", "#4cc9f0", "#ff70a6", "#70e000", "#ff9f1c", "#cdb4ff"][labels.index(item["label"]) % 6]
        axis.add_patch(plt.Rectangle((left, top), right - left, bottom - top, fill=False, ec=color, lw=1))
        if item["label"] not in named:
            axis.text(left + 8, top + 10, item["label"], fontsize=5, va="top", clip_on=True,
                      bbox=dict(fc=color, ec="none", pad=.8))
            named.add(item["label"])


def figure_of_explanations(threshold=.6):
    """Top: two X-rays with both explanations. Bottom: the objects in the food pictures."""
    data = read_json(PAGE / "app/data.json")
    figure = plt.figure(figsize=(6.4, 2.75))
    top, bottom = figure.add_gridspec(2, 1, height_ratios=[1, 1.35], hspace=.06)
    axes = top.subgridspec(1, 6, wspace=.04).subplots()
    for k, truth in enumerate(("normal", "pneumonia")):
        example = next(e for e in data["xray"] if e["truth"] == truth and e["answers"][0]["label"] == truth)
        picture = central_square(Image.open(PAGE / example["image"]).convert("RGB"))
        for axis, view, title in zip(axes[3 * k:], (None, "heat", "lime"), (truth.capitalize(), "Grad-CAM", "LIME")):
            axis.imshow(picture)
            if view:
                layer = Image.open(io.BytesIO(base64.b64decode(example["answers"][0][view].split(",")[1]))).convert("RGBA")
                axis.imshow(layer.resize(picture.size, Image.Resampling.BILINEAR))
            axis.set_title(title, pad=3)
    pictures = [Image.open(PAGE / scene["image"]) for scene in data["detection"]]
    ratios = [picture.width / picture.height for picture in pictures]
    scenes = bottom.subgridspec(1, len(pictures), width_ratios=ratios, wspace=.03).subplots()
    for axis, picture, scene in zip(scenes, pictures, data["detection"]):
        draw_objects(axis, picture, [item for item in scene["objects"] if item["score"] >= threshold])
    for axis in [*axes, *scenes]:
        axis.axis("off")
    save(figure, "explain")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    served = [run for run in [*RUNS, "cifar10"] if (RESULTS / f"serving_{run}/info.json").exists()]
    table_of_sub_models(served)
    figures_of_forward_time()
    tests = [BudgetTest(run) for run in RUNS if BudgetTest.exists(run)]
    if tests:
        figures_of_budget(tests)
        figure_of_corrections(tests)
        figure_of_corrected_share(tests)
        tables_of_budget(tests)
    for name, draw in (("scalability_training", figure_of_scalability), ("scalability_serving", figure_of_several_models),
                       ("baselines", figure_of_baselines)):
        if (OUT / f"{name}.csv").exists():
            draw()
    figure_of_explanations()


if __name__ == "__main__":
    main()
