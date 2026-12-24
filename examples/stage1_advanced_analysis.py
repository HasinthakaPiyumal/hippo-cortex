#!/usr/bin/env python3
"""
Advanced Stage 1 analysis: drift analysis, task-by-task breakdown, efficiency curves.

Demonstrates advanced metrics beyond the basics (AA, AIA, FM).

Usage:
    python examples/stage1_advanced_analysis.py --input results/*.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def compute_task_drift(matrix: List[List[float]]) -> List[float]:
    """Compute per-task accuracy degradation from peak."""
    num_tasks = len(matrix)
    drift = []
    for j in range(num_tasks):
        peak = max(matrix[i][j] for i in range(j, num_tasks) if i < num_tasks)
        final = matrix[num_tasks - 1][j]
        drift.append(peak - final)
    return drift


def compute_new_task_learning_curve(matrix: List[List[float]]) -> List[float]:
    """Accuracy on each task immediately after learning it."""
    return [matrix[i][i] for i in range(len(matrix))]


def compute_efficiency_curve(matrix: List[List[float]]) -> Dict[str, List[float]]:
    """Accuracy vs task number (efficiency of learning new tasks)."""
    num_tasks = len(matrix)
    aa_per_task = [np.mean(matrix[i][:i+1]) for i in range(num_tasks)]
    return {
        "task": list(range(num_tasks)),
        "aa": aa_per_task,
        "new_task_acc": compute_new_task_learning_curve(matrix),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Advanced Stage 1 analysis.")
    parser.add_argument("--input", nargs="+", help="Input JSON files")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if not args.input:
        print("Usage: --input results/*.json")
        return

    from glob import glob
    for pattern in args.input:
        for file_path in glob(pattern):
            path = Path(file_path)
            try:
                with open(path) as f:
                    data = json.load(f)
                matrix = data.get("matrix", data) if isinstance(data, dict) else data

                # Compute advanced metrics
                drift = compute_task_drift(matrix)
                efficiency = compute_efficiency_curve(matrix)

                method = data.get("metadata", {}).get("method", path.stem) if isinstance(data, dict) else path.stem

                print(f"\n{method}:")
                print(f"  Task drift (peak→final): {[f'{d:.3f}' for d in drift[:5]]}...")
                print(f"  New task learning: {efficiency['new_task_acc'][:5]}...")
                print(f"  Final AA: {efficiency['aa'][-1]:.4f}")

                if args.verbose:
                    print(f"  Per-task breakdown:")
                    for i in range(len(matrix)):
                        aa_i = np.mean(matrix[i][:i+1])
                        new_acc = matrix[i][i]
                        print(f"    Task {i}: AA={aa_i:.4f}, New={new_acc:.4f}, Drift={drift[i]:.4f}")

            except Exception as e:
                print(f"Failed to process {path}: {e}")


if __name__ == "__main__":
    main()
