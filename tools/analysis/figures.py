"""Draw the chart outputs of P-001, P-003 and P-009 from their data tables.

Usage: uv run --with matplotlib==3.10.* python tools/analysis/figures.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1a1a19", "#5f5e58", "#e6e5e0"
plt.rcParams.update({"font.size": 14, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": GRID, "svg.hashsalt": "inference-engines"})


def table(product):
    return list(csv.DictReader(open(root / "products" / product / "data.csv")))


def clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, product, name):
    fig.savefig(root / "products" / product / name, metadata={"Date": None})
    plt.close(fig)


def gaps():
    rows = table("P-001")
    fig, ax = plt.subplots(figsize=(8, 5.8), layout="constrained")
    for i, r in enumerate(rows):
        for config, colour, shift, marker in (("default", BLUE, -0.17, "o"), ("tuned", ORANGE, 0.17, "D")):
            value, low, high = (float(r[f"gap_{config}{s}"]) for s in ("", "_low", "_high"))
            ax.errorbar(value, i + shift, xerr=[[value - low], [high - value]], fmt=marker, color=colour, markersize=9,
                        capsize=4, linewidth=2.5, label=config.capitalize() if i == 0 else None)
            ax.annotate(f"{value:.0%}", (high, i + shift), xytext=(7, 0), textcoords="offset points", va="center", fontsize=13)
    ax.set_xscale("log")
    ticks = [0.2, 0.4, 1, 2, 4, 10]
    ax.set_xticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.15, 19)
    ax.set_yticks(range(len(rows)), [r["task"] for r in rows])
    ax.invert_yaxis()
    ax.axvline(0.2, color=INK, linestyle="--", linewidth=1)
    ax.annotate("rule threshold", (0.2, -0.45), xytext=(4, 0), textcoords="offset points", fontsize=12, color=MUTED)
    ax.set_ylim(len(rows) - 0.5, -0.65)
    ax.set_xlabel("Fastest over slowest, minus one (log scale, 95% interval)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncols=2, frameon=False)
    clean(ax)
    save(fig, "P-001", "gap-by-workload.svg")


def shares():
    rows = table("P-003")
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained", sharex=True)
    for ax, task in zip(axes.flat, tasks):
        mine = sorted((r for r in rows if r["task"] == task), key=lambda r: float(r["share_tuned"]), reverse=True)
        values = [float(r["share_tuned"]) for r in mine]
        ax.barh(range(len(mine)), values, height=0.66, color=BLUE)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.0%}", (v, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=12)
        ax.set_yticks(range(len(mine)), [r["name"] for r in mine], fontsize=12.5)
        ax.set_ylim(4.5, -0.5)
        ax.set_xlim(0, 1.3)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.set_title(task, loc="left", fontsize=14, fontweight="bold")
        clean(ax)
    fig.supxlabel("Tuned throughput, share of the fastest in the task", fontsize=13)
    save(fig, "P-003", "share-of-fastest.svg")


def times():
    rows = table("P-009")
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    groups = [[r for r in rows if r["task"] == task] for task in tasks]
    fig, axes = plt.subplots(len(tasks), 1, figsize=(8, 10.5), layout="constrained", height_ratios=[len(g) for g in groups])
    for ax, task, mine in zip(axes, tasks, groups):
        longest = max(float(r[f"{c}_s"]) for r in mine for c in ("default", "tuned"))
        for config, colour, shift in (("default", BLUE, -0.2), ("tuned", ORANGE, 0.2)):
            values = [float(r[f"{config}_s"]) for r in mine]
            ax.barh([i + shift for i in range(len(mine))], values, height=0.36, color=colour, label=config.capitalize() if task == tasks[0] else None)
            for i, (r, v) in enumerate(zip(mine, values)):
                ax.annotate(f"{v:.0f} s · {float(r[f'{config}_times']):.2f}×", (v, i + shift), xytext=(4, 0), textcoords="offset points", va="center", fontsize=10.5)
        ax.set_yticks(range(len(mine)), [r["name"] for r in mine], fontsize=12)
        ax.set_ylim(len(mine) - 0.5, -0.5)
        ax.set_xlim(0, longest * 1.24)
        ax.tick_params(axis="x", labelsize=11)
        ax.set_title(task, loc="left", fontsize=13, fontweight="bold")
        clean(ax)
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    fig.supxlabel("Seconds to finish the whole set of inputs; × is against the fastest under the same setting", fontsize=11.5)
    save(fig, "P-009", "job-time.svg")


gaps()
shares()
times()
