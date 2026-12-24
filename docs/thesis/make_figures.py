"""Redraw the thesis result figures from their numbers.

Writes, into thesis_template/chapters/chapter0X/figures:
  fig_til_cil, fig_main_aa, fig_main_fm, fig_aa_curve, fig_oracle,
  fig_lastrow, fig_trace_width, fig_drift_gain, fig_t20, fig_trace_choice,
  fig_old_new.
Means match Tables 4.2-4.9 and B.1-B.4. Standard deviations over seeds and
the per-task curves come from the W&B project hippocortex-stage1:
  CIFAR-100, Inf-SSM's setup: e2f3ecd26152, 780be32cfb1b, 3ff8b8794c27
  CIFAR-100, Mamba-CL's setup: ddb3c9ed3010, a76b502fe2b3, a8fe53c94e0e
  ImageNet-R, Mamba-CL learner: 87622137c89e, d07da2d5d31a, a1fd3ac34f62
  ImageNet-R, Inf-SSM + sleep: 23d18e63808d, 275ede6e0637, e7b0c4803b84
  Caltech-256: 1f60f7818366; no projection: b94fae6f5a65
  20 tasks: 5632d07dff36 (CIFAR-100), 335d91436c7b (ImageNet-R)
fig_trace_choice: scripts/sleep_head_experiment.py on frozen features, seed 0
(docs/sleep_experiment_results.md, section 3).

Run from the repository root:  python docs/thesis/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).parent / "thesis_template" / "chapters"
CH1 = ROOT / "chapter01" / "figures"
CH4 = ROOT / "chapter04" / "figures"

GREY, BLUE, GREEN, ORANGE = "#8a8a8a", "#257de0", "#00b894", "#f47230"
PURPLE, LIGHT_BLUE, LIGHT_GREY = "#b07cc6", "#9dc8f7", "#c8c8c8"
ERR = dict(ecolor="#444444", elinewidth=0.9, capsize=2.5, capthick=0.9)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 11,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "xtick.labelcolor": "#666666",
    "ytick.labelcolor": "#666666",
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.9,
    "hatch.linewidth": 0.8,
    "pdf.fonttype": 42,
})


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def r1(x):
    """Round half up to one decimal, as in the text (38.65 -> 38.7)."""
    return f"{np.floor(x * 10 + 0.5 + 1e-9) / 10:.1f}"


def grouped_bars(ax, groups, series, ymax, ylabel, label_pad):
    """series: list of (name, colour, [(mean, std) or None per group])."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for k, (name, colour, vals) in enumerate(series):
        xs = x - 0.4 + width * (k + 0.5)
        for xi, v in zip(xs, vals):
            if v is None:
                ax.text(xi, 1.5, "not run", rotation=90, ha="center",
                        va="bottom", fontsize=9, color="#666666")
                continue
            mean, std = v
            ax.bar(xi, mean, width * 0.92, color=colour, zorder=2,
                   label=name if xi == xs[0] else None)
            if std:
                ax.errorbar(xi, mean, yerr=std, fmt="none", zorder=3, **ERR)
            ax.text(xi, mean + (std or 0) + label_pad, r1(mean),
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=len(series), frameon=False, fontsize=10,
              handlelength=1.6, columnspacing=1.4)


def til_cil():
    """Figure 1.2: Mamba-CL in Inf-SSM's setup, Tables 4.2 and 4.5."""
    fig, ax = plt.subplots(figsize=(4.7, 2.8))
    grouped_bars(ax, ["CIFAR-100, 10 tasks", "ImageNet-R, 10 tasks"], [
        ("Task given (TIL)", BLUE, [(96.50, 0.17), (84.32, 0.14)]),
        ("Task not given (CIL)", ORANGE, [(62.30, 0.62), (68.84, 1.64)]),
    ], ymax=108, ylabel="Final accuracy (%)", label_pad=1.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    save(fig, CH1 / "fig_til_cil.pdf")


GROUPS = ["CIFAR-100\n(Inf-SSM setup)", "CIFAR-100\n(Mamba-CL setup)",
          "ImageNet-R\n(Inf-SSM setup)"]


def main_aa_fm():
    """Figures 4.2 and 4.3: Tables 4.2, 4.4 and 4.5."""
    aa = [
        ("Inf-SSM", PURPLE, [(23.33, 2.49), None, (38.65, 3.32)]),
        ("Mamba-CL", GREY, [(62.30, 0.62), (79.95, 0.08), (68.84, 1.64)]),
        ("Sleep replay only", BLUE, [(74.24, 0.11), (83.31, 0.58), (72.66, 0.11)]),
        ("HippoCortex", ORANGE, [(74.66, 0.32), (83.68, 0.04), (73.14, 0.09)]),
    ]
    fm = [
        ("Inf-SSM", PURPLE, [(26.52, 6.00), None, (41.84, 2.45)]),
        ("Mamba-CL", GREY, [(34.44, 0.47), (8.61, 0.24), (13.53, 2.43)]),
        ("Sleep replay only", BLUE, [(21.78, 0.19), (10.19, 0.62), (10.77, 0.47)]),
        ("HippoCortex", ORANGE, [(10.82, 0.39), (6.96, 0.20), (2.67, 0.23)]),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    grouped_bars(ax, GROUPS, aa, ymax=100,
                 ylabel="Final average accuracy (%)", label_pad=1.0)
    save(fig, CH4 / "fig_main_aa.pdf")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    grouped_bars(ax, GROUPS, fm, ymax=50,
                 ylabel="Forgetting (points, lower is better)", label_pad=0.6)
    save(fig, CH4 / "fig_main_fm.pdf")


# Table B.1 and W&B: AA after each task, CIFAR-100, Inf-SSM's setup.
CURVES = [
    ("Mamba-CL", GREY, "o",
     [98.73, 89.95, 82.73, 80.18, 73.81, 69.52, 69.42, 67.62, 66.39, 62.30],
     [0.15, 0.10, 0.45, 0.29, 0.74, 0.83, 0.62, 0.59, 0.60, 0.62]),
    ("Sleep replay only", BLUE, "s",
     [98.77, 91.60, 85.20, 83.93, 81.19, 79.49, 79.81, 77.92, 77.32, 74.24],
     [0.12, 0.51, 0.73, 0.31, 0.44, 0.27, 0.46, 0.18, 0.47, 0.11]),
    ("Sleep + SDC-style", GREEN, "^",
     [98.80, 93.15, 86.90, 84.08, 80.33, 77.64, 76.62, 74.96, 73.37, 70.38],
     [0.10, 0.51, 0.35, 0.58, 0.54, 0.41, 0.72, 0.54, 0.64, 0.65]),
    ("HippoCortex", ORANGE, "D",
     [98.80, 94.05, 90.47, 87.35, 85.25, 82.39, 80.24, 77.62, 75.76, 74.66],
     [0.10, 0.15, 0.43, 0.11, 0.62, 0.21, 0.16, 0.42, 0.21, 0.32]),
]


def aa_curve():
    """Figure 4.4, with a band of one standard deviation over seeds."""
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    tasks = np.arange(1, 11)
    for name, colour, marker, ys, sd in CURVES:
        ys, sd = np.array(ys), np.array(sd)
        ax.fill_between(tasks, ys - sd, ys + sd, color=colour, alpha=0.18,
                        linewidth=0, zorder=2)
        ax.plot(tasks, ys, color=colour, marker=marker, markersize=5.5,
                linewidth=2.2, label=name, zorder=3)
    nudge = {"HippoCortex": 1.3, "Sleep replay only": -1.3}
    for name, colour, _, ys, _ in CURVES:
        ax.annotate(r1(ys[-1]), (10, ys[-1] + nudge.get(name, 0.0)),
                    xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=10, color=colour, fontweight="bold")
    ax.set_xticks(tasks)
    ax.set_xlim(0.7, 10.9)
    ax.set_ylim(55, 101)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_xlabel("Tasks learned")
    ax.set_ylabel("Average accuracy on seen classes (%)")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=10)
    save(fig, CH4 / "fig_aa_curve.pdf")


# Table B.4: AA after 3 tasks, seed 0.
ORACLE = [
    ("Mamba-CL", 82.83, GREY),
    ("Sleep replay only", 84.20, BLUE),
    ("Real stored features", 83.87, LIGHT_BLUE),
    ("Sleep + SDC-style", 87.17, GREEN),
    ("HippoCortex", 89.90, ORANGE),
    ("Real current features", 92.13, LIGHT_GREY),
]


def oracle():
    """Figure 4.5 as a dot plot: no bars or stems on the cut axis."""
    fig, ax = plt.subplots(figsize=(4.6, 2.75))
    rows = list(reversed(ORACLE))
    for y, (name, value, colour) in enumerate(rows):
        ax.scatter([value], [y], s=80, color=colour, edgecolor="white",
                   linewidth=1.2, zorder=3)
        ax.annotate(f"{value:.1f}", (value, y), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=10)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(80, 94)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlabel("Average accuracy after 3 tasks (%)")
    ax.grid(True)
    ax.set_axisbelow(True)
    save(fig, CH4 / "fig_oracle.pdf")


# Table B.2 and W&B: accuracy on each task after task 10.
LASTROW = [
    ("Mamba-CL", GREY,
     [9.60, 40.57, 65.83, 56.87, 73.20, 59.83, 65.20, 73.60, 85.57, 92.73],
     [0.95, 1.40, 1.45, 3.10, 1.90, 0.31, 0.69, 0.95, 0.68, 0.57]),
    ("Sleep replay only", BLUE,
     [53.87, 61.93, 78.03, 65.40, 79.47, 69.10, 72.97, 79.57, 92.00, 90.07],
     [1.50, 0.81, 1.37, 1.13, 0.64, 1.15, 0.78, 0.21, 0.17, 0.46]),
    ("HippoCortex", ORANGE,
     [54.87, 69.30, 83.70, 73.23, 83.40, 78.87, 80.57, 80.37, 84.13, 58.20],
     [1.14, 0.66, 0.20, 0.51, 1.31, 1.36, 0.64, 1.12, 0.35, 1.42]),
]


def lastrow():
    """Figure 4.6."""
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    x = np.arange(1, 11)
    width = 0.27
    for k, (name, colour, ys, sd) in enumerate(LASTROW):
        ax.bar(x + (k - 1) * width, ys, width * 0.92, color=colour,
               label=name, zorder=2)
        ax.errorbar(x + (k - 1) * width, ys, yerr=sd, fmt="none", zorder=3,
                    **ERR)
    ax.set_xticks(x)
    ax.set_xlabel("Task")
    ax.set_ylabel("Accuracy after task 10 (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False, fontsize=10)
    save(fig, CH4 / "fig_lastrow.pdf")


# Table B.3: median trace width per task, seeds 0 and 10.
WIDTH_TASKS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
WIDTH = [
    ("True width", GREY, "o", [2.40, 4.45, 3.77, 2.78, 2.86, 3.19, 3.53, 2.80, 2.27]),
    ("Stored (stale) trace", BLUE, "s", [4.21, 4.89, 3.58, 2.96, 2.68, 3.03, 3.15, 2.66, 2.12]),
    ("Drift-mapped trace", ORANGE, "D", [0.11, 0.14, 0.18, 0.22, 0.27, 0.36, 0.51, 0.70, 1.08]),
]


def trace_width():
    """Figure 4.7 as a dot plot on a log axis."""
    fig, ax = plt.subplots(figsize=(5.1, 2.85))
    for name, colour, marker, ys in WIDTH:
        ax.plot(WIDTH_TASKS, ys, color=colour, marker=marker, markersize=6,
                linewidth=1.6, label=name, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(WIDTH_TASKS)
    ax.set_xlim(0.5, 9.5)
    ax.set_ylim(0.07, 10)
    ax.set_xlabel("Task")
    ax.set_ylabel("Trace width (log scale)")
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False, fontsize=10)
    save(fig, CH4 / "fig_trace_width.pdf")


# AA of the drift-map head minus the stale-trace head, same backbones.
# (label, mean, std over seeds or None, seeds, Inf-SSM learner?)
GAIN = [
    ("Mamba-CL, own setup (3 seeds, p = 0.37)", 0.36, 0.55, 3, False),
    ("Mamba-CL, CIFAR-100 (3 seeds, p = 0.18)", 0.42, 0.37, 3, False),
    ("Mamba-CL, ImageNet-R (3 seeds, p = 0.053)", 0.48, 0.20, 3, False),
    ("Mamba-CL, Caltech-256 (1 seed)", 1.99, None, 1, False),
    ("No projection, CIFAR-100 (1 seed)", 9.21, None, 1, False),
    ("Inf-SSM, ImageNet-R (3 seeds, p = 0.004)", 33.40, 3.85, 3, True),
]


def drift_gain():
    """Figure 4.8: hatched bars are single runs, error bars one std."""
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    rows = list(reversed(GAIN))
    for y, (label, mean, sd, seeds, infssm) in enumerate(rows):
        colour = PURPLE if infssm else BLUE
        if seeds == 1:  # single run: light fill with hatching
            ax.barh(y, mean, 0.62, color="#d6e7fa", edgecolor=colour,
                    linewidth=1.0, hatch="////", zorder=2)
        else:
            ax.barh(y, mean, 0.62, color=colour, zorder=2)
        if sd:
            ax.errorbar(mean, y, xerr=sd, fmt="none", zorder=3, **ERR)
        ax.text(mean + (sd or 0) + 0.5, y, f"+{r1(mean)}", va="center",
                fontsize=10)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_xlim(-1.5, 40)  # room for the error bar that crosses zero
    ax.axvline(0, color="#888888", linewidth=0.9, zorder=2.5)
    ax.set_xlabel("AA gain of the drift map over stale traces (points)")
    ax.grid(True, axis="x")
    ax.set_axisbelow(True)
    save(fig, CH4 / "fig_drift_gain.pdf")


# docs/sleep_experiment_results.md: final AA on frozen features, seed 0.
TRACE_CHOICE = [
    ("No sleep", 58.2, GREY),
    ("One Gaussian per task + CVAE", 42.8, "#6a6a6a"),
    ("Per class, diagonal + CVAE", 66.7, "#6a6a6a"),
    ("Per class, diagonal Gaussian", 68.8, BLUE),
    ("Per class, rank 8", 72.8, BLUE),
    ("Per class, rank 16 (chosen)", 73.2, ORANGE),
    ("Per class, rank 32", 73.9, BLUE),
    ("Per class, rank 64", 74.3, BLUE),
    ("Real features", 74.7, GREY),
]


def trace_choice():
    """Figure 4.1: what to store per class."""
    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    rows = list(reversed(TRACE_CHOICE))
    for y, (_, value, colour) in enumerate(rows):
        ax.barh(y, value, 0.66, color=colour, zorder=2)
        ax.text(value + 0.8, y, f"{value:.1f}", va="center", fontsize=10,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.axvline(TRACE_CHOICE[0][1], color="#666666", linewidth=1.0,
               linestyle="--", zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_xlim(0, 85)
    ax.set_xlabel("Final average accuracy (%)")
    ax.grid(True, axis="x")
    ax.set_axisbelow(True)
    save(fig, CH4 / "fig_trace_choice.pdf")


# W&B: AA after each task, 20 tasks, seed 0 (plain, stale, drift map).
T20 = {
    "CIFAR-100, 20 tasks": [
        (99.40, 99.20, 99.20), (96.80, 97.90, 97.90), (89.40, 91.40, 93.33), (84.55, 89.30, 91.55),
        (80.16, 86.68, 89.28), (78.80, 85.67, 87.60), (79.20, 84.14, 86.49), (74.20, 82.22, 84.67),
        (71.93, 81.56, 83.33), (68.24, 79.22, 80.86), (64.96, 77.60, 79.09), (62.57, 75.25, 77.22),
        (59.45, 74.22, 74.49), (61.94, 74.14, 73.87), (59.53, 72.65, 70.65), (60.55, 71.89, 70.78),
        (57.76, 71.42, 68.80), (59.62, 72.38, 69.43), (59.55, 71.18, 70.12), (56.59, 69.52, 66.98),
    ],
    "ImageNet-R, 20 tasks": [
        (88.25, 89.34, 89.07), (84.15, 85.39, 85.00), (81.79, 82.09, 83.54), (77.95, 79.78, 81.06),
        (77.92, 79.70, 80.91), (75.47, 78.98, 80.68), (75.94, 80.29, 81.63), (74.44, 78.86, 79.91),
        (73.96, 79.33, 79.30), (72.50, 77.70, 77.55), (71.33, 77.00, 76.14), (70.99, 76.40, 76.22),
        (70.13, 75.15, 75.23), (69.39, 74.47, 74.47), (68.62, 74.17, 73.91), (67.30, 73.27, 72.95),
        (67.15, 73.24, 72.34), (66.66, 72.46, 72.31), (66.38, 72.25, 72.19), (65.89, 71.61, 70.96),
    ],
}


def t20(data):
    """Figure 4.9 with one y-axis for both panels."""
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.1), sharey=True)
    names = [("Mamba-CL", GREY), ("Sleep replay only", BLUE),
             ("HippoCortex", ORANGE)]
    for ax, (title, rows) in zip(axes, data.items()):
        rows = np.array(rows)
        x = np.arange(1, len(rows) + 1)
        for j, (name, colour) in enumerate(names):
            ax.plot(x, rows[:, j], color=colour, linewidth=2.0, label=name)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("Tasks learned")
        ax.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Average accuracy (%)")
    axes[0].set_ylim(50, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.98),
               ncol=3, frameon=False, fontsize=10)
    fig.tight_layout()
    save(fig, CH4 / "fig_t20.pdf")


# W&B: final accuracy on the old tasks and on the newest task.
# (label, old: stale, map, newest: stale, map)
OLD_NEW = [
    ("Mamba-CL, CIFAR-100", 72.48, 76.49, 90.07, 58.20),
    ("Mamba-CL, own setup", 82.93, 83.82, 86.73, 82.37),
    ("Mamba-CL, ImageNet-R", 71.91, 74.26, 79.44, 63.06),
    ("Mamba-CL, Caltech-256*", 85.301, 88.348, 91.19, 83.63),
    ("CIFAR-100, 20 tasks*", 68.55, 69.29, 88.00, 23.00),
    ("ImageNet-R, 20 tasks*", 71.72, 72.19, 69.49, 47.46),
    ("No projection, CIFAR-100*", 26.21, 37.31, 98.60, 90.80),
    ("Inf-SSM, ImageNet-R", 17.06, 56.28, 78.24, 59.26),
]


def old_new():
    """What the drift map changes on old tasks and on the newest task."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3), sharey=True)
    rows = list(reversed(OLD_NEW))
    for ax, title, k in zip(axes, ("Old tasks", "Newest task"), (1, 3)):
        for y, row in enumerate(rows):
            stale, mapped = row[k], row[k + 1]
            ax.plot([stale, mapped], [y, y], color="#bbbbbb", linewidth=2.2,
                    zorder=2)
            ax.scatter([stale], [y], s=46, color=BLUE, marker="s", zorder=3,
                       label="Sleep replay only" if y == 0 else None)
            ax.scatter([mapped], [y], s=46, color=ORANGE, marker="D", zorder=3,
                       label="HippoCortex" if y == 0 else None)
            change = mapped - stale
            sign = "+" if change > 0 else "\N{MINUS SIGN}"
            ax.text(106, y, f"{sign}{r1(abs(change))}", va="center",
                    ha="left", fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(0, 104)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Final accuracy (%)")
        ax.grid(True, axis="x")
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2.6)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.6, 0.98),
               ncol=2, frameon=False, fontsize=10)
    save(fig, CH4 / "fig_old_new.pdf")


if __name__ == "__main__":
    til_cil()
    trace_choice()
    main_aa_fm()
    aa_curve()
    oracle()
    lastrow()
    trace_width()
    drift_gain()
    t20(T20)
    old_new()
    print("figures written to", CH1, "and", CH4)
