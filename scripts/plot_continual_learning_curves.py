#!/usr/bin/env python3
"""
Visualization utilities for Stage 1 continual learning results.

Plots per-task accuracy curves, forgetting measures, and multi-method comparisons.

Usage:
    python scripts/plot_continual_learning_curves.py \\
        --input results/mamba_cl_seed*.json results/inf_ssm_seed*.json \\
        --out-dir plots/ --format png pdf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def load_result_matrix_simple(path: Path) -> Optional[List[List[float]]]:
    """Load result matrix from JSON file."""
    try:
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data.get("matrix", data.get("result_matrix"))
        return data
    except Exception:
        return None


def compute_aa_per_task(matrix: List[List[float]]) -> List[float]:
    """Compute AA for each task."""
    aa_list = []
    for k in range(len(matrix)):
        row = matrix[k]
        valid_vals = [v for v in row[:k+1] if v is not None and v == v]
        if valid_vals:
            aa_list.append(np.mean(valid_vals))
    return aa_list


def compute_fm_per_task(matrix: List[List[float]]) -> List[float]:
    """Compute FM for each task."""
    fm_list = []
    for k in range(len(matrix)):
        if k == 0:
            fm_list.append(0.0)
        else:
            forgetting = []
            for j in range(k):
                peak = max(matrix[i][j] for i in range(j, k) if i < len(matrix) and j < len(matrix[i]))
                final = matrix[k][j]
                forgetting.append(peak - final)
            fm_list.append(np.mean(forgetting) if forgetting else 0.0)
    return fm_list


def plot_accuracy_curves(
    methods_data: Dict[str, List[Tuple[str, List[float]]]],
    out_path: Path,
) -> None:
    """Plot AA curves for all methods."""
    if not HAS_MATPLOTLIB:
        print("Warning: matplotlib not available, skipping plots")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(methods_data)))

    for (method, color) in zip(methods_data.keys(), colors):
        aa_list = methods_data[method]
        aa_values = [aa for _, aa in aa_list]
        aa_mean = np.mean(aa_values, axis=0)
        aa_std = np.std(aa_values, axis=0) if len(aa_values) > 1 else np.zeros_like(aa_mean)

        tasks = np.arange(len(aa_mean))
        ax.plot(tasks, aa_mean, marker="o", label=method, color=color, linewidth=2)
        ax.fill_between(
            tasks,
            np.array(aa_mean) - np.array(aa_std),
            np.array(aa_mean) + np.array(aa_std),
            alpha=0.2, color=color
        )

    ax.set_xlabel("Task", fontsize=12)
    ax.set_ylabel("Average Accuracy (AA)", fontsize=12)
    ax.set_title("Average Accuracy per Task", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close(fig)


def plot_forgetting_curves(
    methods_data: Dict[str, List[Tuple[str, List[float]]]],
    out_path: Path,
) -> None:
    """Plot FM curves for all methods."""
    if not HAS_MATPLOTLIB:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(methods_data)))

    for (method, color) in zip(methods_data.keys(), colors):
        fm_list = methods_data[method]
        fm_values = [fm for _, fm in fm_list]
        fm_mean = np.mean(fm_values, axis=0)
        fm_std = np.std(fm_values, axis=0) if len(fm_values) > 1 else np.zeros_like(fm_mean)

        tasks = np.arange(len(fm_mean))
        ax.plot(tasks, fm_mean, marker="s", label=method, color=color, linewidth=2)
        ax.fill_between(
            tasks,
            np.array(fm_mean) - np.array(fm_std),
            np.array(fm_mean) + np.array(fm_std),
            alpha=0.2, color=color
        )

    ax.set_xlabel("Task", fontsize=12)
    ax.set_ylabel("Forgetting Measure (FM)", fontsize=12)
    ax.set_title("Forgetting per Task (lower is better)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close(fig)


def plot_heatmap(
    matrix: List[List[float]],
    method_name: str,
    out_path: Path,
) -> None:
    """Plot result matrix as heatmap."""
    if not HAS_MATPLOTLIB:
        return

    # Convert to numpy array, fill upper triangle with white
    data = np.array(matrix, dtype=float)
    num_tasks = len(data)
    for i in range(num_tasks):
        for j in range(i+1, num_tasks):
            data[i][j] = np.nan

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(data, cmap="viridis", aspect="auto", vmin=0, vmax=1)

    ax.set_xlabel("Task", fontsize=11)
    ax.set_ylabel("Task (after training)", fontsize=11)
    ax.set_title(f"Result Matrix Heatmap: {method_name}", fontsize=13, fontweight="bold")
    ax.set_xticks(range(num_tasks))
    ax.set_yticks(range(num_tasks))

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Accuracy", fontsize=11)

    # Add text annotations
    for i in range(num_tasks):
        for j in range(i+1):
            val = data[i][j]
            text = ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                          color="white" if val > 0.5 else "black", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot continual learning results."
    )
    parser.add_argument("--input", nargs="*", help="Input JSON files (glob patterns)")
    parser.add_argument("--out-dir", default=".", help="Output directory")
    parser.add_argument("--format", default="png", choices=["png", "pdf", "both"],
                       help="Output format")
    args = parser.parse_args()

    if not HAS_MATPLOTLIB:
        print("Error: matplotlib required. Install with: pip install matplotlib")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.input:
        print("No input files. Use --input to specify JSON files.")
        return

    # Load all data
    methods_aa: Dict[str, List[List[float]]] = {}
    methods_fm: Dict[str, List[List[float]]] = {}
    all_matrices: Dict[str, List[List[float]]] = {}

    from glob import glob
    for pattern in args.input:
        for file_path in glob(pattern):
            path = Path(file_path)
            matrix = load_result_matrix_simple(path)
            if matrix is None:
                continue

            # Extract method name
            method = path.stem.rsplit("_seed", 1)[0] if "_seed" in path.stem else path.stem

            aa = compute_aa_per_task(matrix)
            fm = compute_fm_per_task(matrix)

            if method not in methods_aa:
                methods_aa[method] = []
                methods_fm[method] = []
                all_matrices[method] = []

            methods_aa[method].append(aa)
            methods_fm[method].append(fm)
            all_matrices[method].append(matrix)

            print(f"Loaded {method}: {len(matrix)} tasks")

    # Plot AA curves
    if methods_aa:
        aa_data = {m: [(f"seed_{i}", aa) for i, aa in enumerate(acs)]
                   for m, acs in methods_aa.items()}
        aa_path = out_dir / f"accuracy_curves.png"
        plot_accuracy_curves(aa_data, aa_path)

    # Plot FM curves
    if methods_fm:
        fm_data = {m: [(f"seed_{i}", fm) for i, fm in enumerate(fms)]
                   for m, fms in methods_fm.items()}
        fm_path = out_dir / f"forgetting_curves.png"
        plot_forgetting_curves(fm_data, fm_path)

    # Plot heatmaps for each method (first seed)
    for method, matrices in all_matrices.items():
        if matrices:
            hm_path = out_dir / f"heatmap_{method}_seed0.png"
            plot_heatmap(matrices[0], method, hm_path)

    print(f"✓ Plots saved to {out_dir}")


if __name__ == "__main__":
    main()
