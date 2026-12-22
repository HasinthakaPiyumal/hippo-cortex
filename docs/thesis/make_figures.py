"""Redraw the thesis figures whose numbers sit in appendix B.

Writes fig_aa_curve.pdf (Table B.1) and fig_oracle.pdf (Table B.4) into
thesis_template/chapters/chapter04/figures. The other chapter 4 figures
were drawn the same way from the tables in chapter 4.

Run from the repository root:  python docs/thesis/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).parent / "thesis_template" / "chapters" / "chapter04" / "figures"

GREY, BLUE, GREEN, ORANGE = "#8a8a8a", "#257de0", "#00b894", "#f47230"
LIGHT_BLUE, LIGHT_GREY = "#9dc8f7", "#c8c8c8"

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
    "pdf.fonttype": 42,
})

# Table B.1: AA after each task, CIFAR-100, Inf-SSM's setup, mean of 3 seeds.
CURVES = [
    ("Mamba-CL", GREY, "o",
     [98.7, 90.0, 82.7, 80.2, 73.8, 69.5, 69.4, 67.6, 66.4, 62.3]),
    ("Sleep replay only", BLUE, "s",
     [98.8, 91.6, 85.2, 83.9, 81.2, 79.5, 79.8, 77.9, 77.3, 74.2]),
    ("Sleep + SDC-style", GREEN, "^",
     [98.8, 93.2, 86.9, 84.1, 80.3, 77.6, 76.6, 75.0, 73.4, 70.4]),
    ("HippoCortex", ORANGE, "D",
     [98.8, 94.1, 90.5, 87.4, 85.3, 82.4, 80.2, 77.6, 75.8, 74.7]),
]

# Table B.4: AA after 3 tasks, seed 0.
ORACLE = [
    ("Mamba-CL", 82.83, GREY),
    ("Sleep replay only", 84.20, BLUE),
    ("Real stored features", 83.87, LIGHT_BLUE),
    ("Sleep + SDC-style", 87.17, GREEN),
    ("HippoCortex", 89.90, ORANGE),
    ("Real current features", 92.13, LIGHT_GREY),
]


def aa_curve():
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    tasks = range(1, 11)
    for name, colour, marker, ys in CURVES:
        ax.plot(tasks, ys, color=colour, marker=marker, markersize=5.5,
                linewidth=2.2, label=name, zorder=3)
    # End labels, nudged apart where the last points are close.
    ends = {"HippoCortex": 1.0, "Sleep replay only": -1.0}
    for name, _, _, ys in CURVES:
        ax.annotate(f"{ys[-1]:.1f}", (10, ys[-1] + ends.get(name, 0.0)),
                    xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=10)
    ax.set_xticks(list(tasks))
    ax.set_xlim(0.7, 10.9)
    ax.set_ylim(55, 101)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_xlabel("Tasks learned")
    ax.set_ylabel("Average accuracy on seen classes (%)")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=10)
    fig.savefig(OUT / "fig_aa_curve.pdf", bbox_inches="tight")
    plt.close(fig)


def oracle():
    fig, ax = plt.subplots(figsize=(6.0, 2.75))
    rows = list(reversed(ORACLE))
    for y, (name, value, colour) in enumerate(rows):
        ax.plot([80, value], [y, y], color="#dddddd", linewidth=2.5,
                solid_capstyle="butt", zorder=1)
        ax.scatter([value], [y], s=70, color=colour, edgecolor="white",
                   linewidth=1.2, zorder=3)
        ax.annotate(f"{value:.1f}", (value, y), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=10)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(80, 94)
    ax.set_ylim(-0.3, len(rows) - 0.7)
    ax.set_xlabel("Average accuracy after 3 tasks (%)")
    ax.grid(True, axis="x")
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig_oracle.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    aa_curve()
    oracle()
    print("wrote", OUT / "fig_aa_curve.pdf", "and", OUT / "fig_oracle.pdf")
