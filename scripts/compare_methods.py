#!/usr/bin/env python3
"""
Compare continual learning methods and generate comparison tables.

Usage:
    python scripts/compare_methods.py \\
        --method mamba_cl results/mamba_cl_seed*.json \\
        --method inf_ssm results/inf_ssm_seed*.json \\
        --out-dir comparisons/ --format md latex
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def load_matrix_simple(path: Path) -> List[List[float]]:
    """Load result matrix from JSON."""
    try:
        with open(path) as f:
            data = json.load(f)
        return data.get("matrix", data) if isinstance(data, dict) else data
    except Exception:
        return None


def compute_final_metrics(matrix: List[List[float]]) -> Dict[str, float]:
    """Compute AA, AIA, FM for final task."""
    num_tasks = len(matrix)
    if num_tasks < 1:
        return {}

    k = num_tasks - 1
    # AA
    aa = np.mean(matrix[k][:k+1])
    # AIA
    aia_sum = sum(np.mean(matrix[i][:i+1]) for i in range(k+1))
    aia = aia_sum / (k + 1)
    # FM
    fm = 0.0
    if k > 0:
        for j in range(k):
            peak = max(matrix[i][j] for i in range(j, k) if i < num_tasks)
            final = matrix[k][j]
            fm += peak - final
        fm /= k

    return {"AA": float(aa), "AIA": float(aia), "FM": float(fm), "num_tasks": num_tasks}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare continual learning methods.")
    parser.add_argument("--method", nargs="+", action="append",
                       help="Method name followed by input file patterns")
    parser.add_argument("--out-dir", default=".", help="Output directory")
    parser.add_argument("--format", default="md", choices=["md", "latex", "both"])
    args = parser.parse_args()

    if not args.method:
        print("Usage: --method NAME file1.json file2.json ...")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Parse methods
    methods_data = {}
    for method_spec in args.method:
        if len(method_spec) < 2:
            continue
        method_name = method_spec[0]
        file_patterns = method_spec[1:]

        methods_data[method_name] = []
        from glob import glob
        for pattern in file_patterns:
            for file_path in glob(pattern):
                matrix = load_matrix_simple(Path(file_path))
                if matrix:
                    metrics = compute_final_metrics(matrix)
                    methods_data[method_name].append(metrics)
                    print(f"Loaded {method_name}: {len(matrix)} tasks")

    if not methods_data:
        print("No data loaded.")
        return

    # Aggregate
    comparison = {}
    for method_name, metrics_list in methods_data.items():
        aa_vals = [m["AA"] for m in metrics_list if "AA" in m]
        aia_vals = [m["AIA"] for m in metrics_list if "AIA" in m]
        fm_vals = [m["FM"] for m in metrics_list if "FM" in m]

        comparison[method_name] = {
            "AA": {"mean": np.mean(aa_vals), "std": np.std(aa_vals, ddof=1) if len(aa_vals) > 1 else 0},
            "AIA": {"mean": np.mean(aia_vals), "std": np.std(aia_vals, ddof=1) if len(aia_vals) > 1 else 0},
            "FM": {"mean": np.mean(fm_vals), "std": np.std(fm_vals, ddof=1) if len(fm_vals) > 1 else 0},
            "num_seeds": len(metrics_list),
        }

    # Export Markdown
    if args.format in ["md", "both"]:
        md_path = out_dir / "comparison.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# Method Comparison\n\n")
            f.write("| Method | Num Seeds | AA | AIA | FM |\n")
            f.write("|--------|-----------|----|----|----|\n")
            for method, data in comparison.items():
                aa = data["AA"]["mean"]
                aa_std = data["AA"]["std"]
                aia = data["AIA"]["mean"]
                aia_std = data["AIA"]["std"]
                fm = data["FM"]["mean"]
                fm_std = data["FM"]["std"]
                f.write(f"| {method} | {data['num_seeds']} | "
                       f"{aa:.4f} ± {aa_std:.4f} | "
                       f"{aia:.4f} ± {aia_std:.4f} | "
                       f"{fm:.4f} ± {fm_std:.4f} |\n")
        print(f"Wrote {md_path}")

    # Export LaTeX
    if args.format in ["latex", "both"]:
        tex_path = out_dir / "comparison.tex"
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write("\\begin{table}[h]\n")
            f.write("\\centering\n")
            f.write("\\caption{Method Comparison}\n")
            f.write("\\begin{tabular}{lrrrr}\n")
            f.write("\\toprule\n")
            f.write("Method & Seeds & AA & AIA & FM \\\\\n")
            f.write("\\midrule\n")
            for method, data in comparison.items():
                f.write(f"{method} & {data['num_seeds']} & "
                       f"${data['AA']['mean']:.4f} \\pm {data['AA']['std']:.4f}$ & "
                       f"${data['AIA']['mean']:.4f} \\pm {data['AIA']['std']:.4f}$ & "
                       f"${data['FM']['mean']:.4f} \\pm {data['FM']['std']:.4f}$ \\\\\n")
            f.write("\\bottomrule\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        print(f"Wrote {tex_path}")


if __name__ == "__main__":
    main()
