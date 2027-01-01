"""Draws docs/overview.png, the figure of the README. The numbers in it are read from the results of a run.

    python experiments/overview.py experiments/results/serving_xray_wide docs/overview.png [folder with the Fira Sans and Fira Mono fonts]

Fonts: https://github.com/google/fonts, ofl/firasans and ofl/firamono; without them the default font is used.
One unit of the drawing is a tenth of an inch. Every text is checked against the right edge of its box."""
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"] = "stix"
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scheduler import schedule

SRC, OUT, FONT_DIR = Path(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""
W, H, DPI = 118, 83.5, 200
INK, NAVY, TEAL, MUTED = "#14213D", "#1E3A6E", "#0B8A8A", "#5F6F8A"
BLUE = dict(edge="#7BA7E0", fill="#EEF4FC", title="#2456A6", card="#C5D8F2")
ORANGE = dict(edge="#E7A965", fill="#FEF7EE", title="#B4580F", card="#EFCFA6")
PURPLE = dict(edge="#A893E0", fill="#F5F2FC", title="#5A3EA6", card="#D3C8F0")
LATE = "#D9DEE7"

info = json.loads((SRC / "info.json").read_text())
RATES, P, T, B = info["rates"], info["accuracy"], [1000 * t for t in info["wall_s"]], info["budget_s"]
SHADE = dict(zip(RATES, {4: ["#33418F", "#3F8FD2", "#3DB39E", "#F3B63F"], 3: ["#33418F", "#3DB39E", "#F3B63F"]}[len(RATES)]))
E = {}
if (SRC / "budget.csv").exists():
    E = {(r["method"], int(r["batches"])): r for r in csv.DictReader(open(SRC / "budget.csv"))}
LOADS = sorted({n for m, n in E if m == "online"})
MEASURED = bool(LOADS)          # without a budget test, panel 4 shows the plans and no effective accuracy


def font(name, weight, family="DejaVu Sans"):
    path = os.path.join(FONT_DIR, name)
    return FontProperties(fname=path) if FONT_DIR and os.path.exists(path) else FontProperties(family=family, weight=weight)


FONTS = {"regular": font("FiraSans-Regular.ttf", "normal"), "medium": font("FiraSans-Medium.ttf", "normal"),
         "semibold": font("FiraSans-SemiBold.ttf", "bold"), "bold": font("FiraSans-Bold.ttf", "bold"),
         "mono": font("FiraMono-Regular.ttf", "normal", "DejaVu Sans Mono")}
fig = plt.figure(figsize=(W / 10, H / 10), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
checks = []


def extent(t):
    b = t.get_window_extent(fig.canvas.get_renderer())
    return b.x0 / DPI * 10, b.x1 / DPI * 10


def write(x, y, s, size=11, style="regular", color=INK, ha="left", va="center", limit=None, z=8, spacing=1.28):
    t = ax.text(x, y, s, color=color, ha=ha, va=va, zorder=z, linespacing=spacing)
    t.set_fontproperties(FONTS[style]); t.set_fontsize(size)
    if limit is not None: checks.append((t, limit))
    return t


def rounded(x, y, w, h, face, edge="none", lw=0.0, r=0.4, z=4, **kw):
    r = min(r, w / 2, h / 2)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=face, ec=edge, lw=lw, zorder=z, **kw))


def panel(x, y, w, h, look, n, title):
    rounded(x, y, w, h, look["fill"], look["edge"], lw=2.0, r=2.0, z=1)
    ax.add_patch(plt.Circle((x + 3.6, y + h - 3.7), 1.55, fc=look["title"], ec="none", zorder=7))
    write(x + 3.6, y + h - 3.75, str(n), size=11.5, style="bold", color="white", ha="center")
    write(x + 6.2, y + h - 3.7, title, size=14, style="semibold", color=look["title"], limit=x + w - 1)


def card(x, y, w, h, look):
    rounded(x, y, w, h, "white", look["card"], lw=1.4, r=1.3, z=2)


def arrow(p, q, color=NAVY, lw=2.3, scale=18, style=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=scale, lw=lw, color=color, shrinkA=0, shrinkB=0,
                                 zorder=6, capstyle="round", joinstyle="round", connectionstyle=style or "arc3"))


def label(r):
    return f"{r:g}"


# ================================================================================ 1. one network, several widths
X0, Y0, PH = 2, 46.5, 35
panel(X0, Y0, 35, PH, BLUE, 1, "Train once")
card(X0 + 2, Y0 + 2, 31, PH - 9.2, BLUE)
cells, size, gap = 8, 1.62, 0.28
cols = [X0 + 5.6 + 6.6 * k for k in range(4)]; base = Y0 + 9.3
band = {}                       # channel -> the smallest sub-model that uses it
for c in range(cells):
    band[c] = min(r for r in RATES if round(r * cells) > c)
top = lambda n: base + n * (size + gap) - gap
for a, b in zip(cols, cols[1:]):
    for r in RATES:             # every sub-model is a prefix of the channels of all layers
        ax.add_patch(Polygon([(a + size, base), (b, base), (b, top(round(r * cells))), (a + size, top(round(r * cells)))],
                             fc="white", ec="none", zorder=3 + .01 * (8 - round(r * cells))))
        ax.add_patch(Polygon([(a + size, base), (b, base), (b, top(round(r * cells))), (a + size, top(round(r * cells)))],
                             fc=SHADE[r], alpha=.22, ec="none", zorder=3.005 + .01 * (8 - round(r * cells))))
for x in cols:
    for c in range(cells):
        rounded(x, base + c * (size + gap), size, size, SHADE[band[c]], r=.35, z=5)
for r in RATES:
    n = round(r * cells); y = top(n)
    ax.plot([cols[-1] + size + .5, cols[-1] + size + 1.6], [y - .8, y - .8], color=SHADE[r], lw=2, zorder=5, solid_capstyle="round")
    write(cols[-1] + size + 2.0, y - .85, label(r), size=10.6, style="medium")
write(X0 + 17.5, Y0 + 6.3, "one set of weights, " + str(len(RATES)) + " widths", size=11.2, style="medium", ha="center")
write(X0 + 17.5, Y0 + 3.9, "slice rate = part of the channels in use", size=9.8, color=MUTED, ha="center")

# ================================================================================ 2. what each sub-model costs and gives
X1 = 42
panel(X1, Y0, 32, PH, ORANGE, 2, "Slice on demand")
card(X1 + 2, Y0 + 2, 28, PH - 9.2, ORANGE)
ytop = Y0 + PH - 10.2
write(X1 + 3.5, ytop, "rate", size=10.6, style="medium", color=MUTED)
write(X1 + 11.7, ytop, "accuracy $p_i$", size=10.6, style="medium", color=MUTED)
write(X1 + 21.6, ytop, "time $t_i$", size=10.6, style="medium", color=MUTED)
step = 21.0 / len(RATES)
for k, r in enumerate(RATES):
    y = ytop - .5 - (k + .5) * step
    rounded(X1 + 3.5, y - 1.0, 2.0, 2.0, SHADE[r], r=.45, z=5)
    write(X1 + 6.3, y, label(r), size=11.2, style="medium")
    write(X1 + 11.7, y, f"{100 * P[k]:.1f}%", size=12.4, style="semibold", limit=X1 + 20.6)
    rounded(X1 + 21.6, y - .1, 7.4 * T[k] / max(T), 1.5, SHADE[r], r=.3, z=5)
    write(X1 + 21.6, y - 1.35, f"{T[k]:.0f} ms", size=9.4, color=MUTED)

# ================================================================================ 3. the schedule
X2 = 79
panel(X2, Y0, 37, PH, PURPLE, 3, "Plan for the budget")
card(X2 + 2, Y0 + 2, 33, PH - 9.2, PURPLE)
write(X2 + 4, ytop, "request", size=10.6, style="medium", color=MUTED)
write(X2 + 11.6, ytop, "$N$ mini-batches, budget $B$", size=11.4, limit=X2 + 34.5)
write(X2 + 18.5, ytop - 5.0, r"$\max\;\; \frac{1}{N}\,\sum_i\, n_i\, p_i$", size=17, ha="center")
write(X2 + 18.5, ytop - 10.0, r"s.t.$\;\;\sum_i n_i\, t_i \leq B,\;\;\; \sum_i n_i \leq N$", size=13, ha="center")
rounded(X2 + 3.6, Y0 + 3.6, 29.8, 7.6, PURPLE["fill"], PURPLE["card"], lw=1.1, r=1.0, z=3)
write(X2 + 5.0, Y0 + 9.0, "solved again before every mini-batch", size=11, style="medium", limit=X2 + 33)
write(X2 + 5.0, Y0 + 6.0, "with the time that is left and the speed\nmeasured so far", size=10, color=MUTED, limit=X2 + 33, spacing=1.15)

arrow((37, Y0 + 17), (42, Y0 + 17)); arrow((74, Y0 + 17), (79, Y0 + 17))
write(76.5, Y0 + 19.2, "$p_i, t_i$", size=12, ha="center")

# ================================================================================ 4. one request, served three ways
GREEN = dict(edge="#86C79B", fill="#F0F8F2", title="#1F7A45", card="#BFE0C9")
Bh = 38.5
panel(2, 2, 114, Bh, GREEN, 4, "Serve")
card(4, 4, 65, Bh - 8.6, GREEN); card(71, 4, 43, Bh - 8.6, GREEN)
plan_of = lambda q: [int(E["online", q][f"n_{r}"]) for r in RATES] if MEASURED else schedule(P, info["wall_s"], q, B)[0].tolist()
SIZES = LOADS or list(range(100, 1501, 50))
mixed = [q for q in SIZES if sum(v > 0 for v in plan_of(q)) > 1]
n = min(mixed, key=lambda q: abs(q - 550 * 32 / info["batch"]))             # one request that needs a mix
write(6, 29.6, f"one request of {n * info['batch']:,} images, budget {B:g} s", size=11.6, style="semibold", limit=60)
tx0, tx1 = 25.0, 53.0 if MEASURED else 61.0
sec = (tx1 - tx0) / B
for k, (m, name) in enumerate([(RATES[0], "largest only"), (RATES[-1], "smallest only"), ("online", "SINGA-Easy")]):
    y, ours = 23.4 - 6.7 * k, m == "online"
    if ours: done = plan_of(n)
    else:
        i = RATES.index(m); done = [0] * len(RATES)
        done[i] = int(E[str(m), n]["done"]) if MEASURED else min(n, int(B / info["wall_s"][i]))
    late = n - sum(done)
    note = f"{100 * late / n:.0f}% too late" if late > 0 else "in time, more accurate" if ours else "in time, less accurate"
    write(6, y + 1.05, name, size=11.6, style="semibold" if ours else "medium", color=GREEN["title"] if ours else INK, limit=tx0)
    write(6, y - 1.35, note, size=9.6, color=MUTED, limit=tx0)
    x, share = tx0, np.array([done[i] * T[i] / 1000 for i in range(len(RATES))])
    share *= min(1.0, B / share.sum())
    for i in reversed(range(len(RATES))):                   # the small sub-models run first
        w = share[i] * sec
        if w <= 0.05: continue
        blocks = max(1, round(w / (T[i] / max(T) * 2.0))); bw = w / blocks
        for b in range(blocks): rounded(x + b * bw + .06, y - 1.9, bw - .12, 3.8, SHADE[RATES[i]], r=.3, z=5)
        x += w
    if late > 0:
        for b in range(2): rounded(tx1 + .7 + b * 2.0, y - 1.9, 1.75, 3.8, LATE, "#AAB4C4", lw=.9, r=.3, z=5, hatch="////")
    if MEASURED:
        write(66.9, y, f"{100 * float(E[str(m), n]['effective_accuracy']):.1f}%", size=13.5 if ours else 12, style="bold" if ours else "medium", ha="right",
              color=GREEN["title"] if ours else INK)
ax.plot([tx1, tx1], [6.6, 27.0], color="#C0392B", lw=1.8, ls=(0, (3, 2)), zorder=7)
write(tx1, 5.5, f"$B$ = {B:g} s", size=10.4, style="medium", color="#C0392B", ha="center")
if MEASURED: write(66.9, 28.2, "effective\naccuracy", size=9.2, color=MUTED, ha="right", spacing=1.05)
arrow((tx0, 6.4), (tx0 + 7, 6.4), color=MUTED, lw=1.2, scale=10); write(tx0 + 7.8, 6.4, "time", size=9.4, color=MUTED)

sub = fig.add_axes([78.5 / W, 9.6 / H, 31.0 / W, 17.4 / H], zorder=9); sub.set_facecolor("none")
xs = np.array(SIZES) * info["batch"] / 1000
if MEASURED:                                                # effective accuracy for all request sizes
    write(73, 29.6, "effective accuracy for any request size", size=11.6, style="semibold", limit=113.5)
    for r in RATES:
        v = [100 * float(E[str(r), q]["effective_accuracy"]) for q in SIZES]
        sub.plot(xs, v, color=SHADE[r], lw=1.5, zorder=3)
        sub.annotate(label(r), (xs[-1], v[-1]), xytext=(3, 0), textcoords="offset points", va="center", fontproperties=FONTS["medium"], fontsize=9.4, color=INK, annotation_clip=False)
    v = [100 * float(E["online", q]["effective_accuracy"]) for q in SIZES]
    sub.plot(xs, v, color=GREEN["title"], lw=5.5, alpha=.28, zorder=2, solid_capstyle="round"); sub.plot(xs, v, color=GREEN["title"], lw=1.6, ls=(0, (1.2, 1.2)), zorder=4)
    sub.plot([.52, .60], [.955, .955], transform=sub.transAxes, color=GREEN["title"], lw=5.5, alpha=.28, solid_capstyle="round")
    sub.plot([.52, .60], [.955, .955], transform=sub.transAxes, color=GREEN["title"], lw=1.6, ls=(0, (1.2, 1.2)))
    sub.text(.63, .95, "SINGA-Easy", transform=sub.transAxes, va="center", fontproperties=FONTS["semibold"], fontsize=10.2, color=GREEN["title"])
else:                                                       # the mix for all request sizes
    write(73, 29.6, "sub-models used for each request size", size=11.6, style="semibold", limit=113.5)
    share = np.array([[v / q * 100 for v in plan_of(q)] for q in SIZES]).T
    sub.stackplot(xs, share[::-1], colors=[SHADE[r] for r in RATES[::-1]], edgecolor="white", linewidth=1.2, zorder=2)
    base = np.zeros(len(xs))
    for r, v in list(zip(RATES, share))[::-1]:              # write the rate where its area is widest
        q = int(np.median(np.flatnonzero(v > (99 if v.max() > 99 else .5 * v.max()))))
        if v.max() > 15: sub.text(xs[q], base[q] + v[q] / 2, label(r), ha="center", va="center", fontproperties=FONTS["semibold"], fontsize=11, color="white" if r > .25 else INK, zorder=5)
        base += v
sub.set_xlim(0 if MEASURED else xs[0], xs[-1]); sub.set_ylim(0, 100); sub.grid(axis="y", color="#DDE5DF", lw=.8); sub.set_axisbelow(True)
for side in ("top", "right", "left"): sub.spines[side].set_visible(False)
sub.spines["bottom"].set_color("#7C8DA6"); sub.tick_params(length=0)
sub.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
for t in sub.get_xticklabels() + sub.get_yticklabels(): t.set_fontproperties(FONTS["regular"]); t.set_fontsize(9.2); t.set_color(MUTED)
write(94, 5.6, "images in one request (thousand)", size=9.8, color=MUTED, ha="center")
mid = (Y0 + 2 + Bh) / 2
arrow((86.5, Y0), (86.5, 2 + Bh), lw=2.7, scale=17); write(87.9, mid, "plan $n_i$", size=11, style="medium")
arrow((101.5, 2 + Bh), (101.5, Y0), color=TEAL, lw=2.7, scale=17); write(102.9, mid, "time measured", size=11, style="medium", color=TEAL, limit=W)

fig.canvas.draw()
for t, limit in checks:
    if extent(t)[1] > limit: print(f"TOO WIDE by {extent(t)[1] - limit:.1f}: {t.get_text()!r}")
fig.savefig(OUT, facecolor="white")
