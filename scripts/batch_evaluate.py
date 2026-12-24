#!/usr/bin/env python3
"""
Batch evaluation script for running complete evaluation on multiple method results.

Runs: validate → aggregate → test → export all in one command.

Usage:
    python scripts/batch_evaluate.py --input-dir results/ --output-dir reports/
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import List


def run_validation(input_dir: Path) -> bool:
    """Validate all result matrices."""
    print("[1/4] Validating result matrices...")
    result = subprocess.run(
        ["python", "scripts/validate_results.py", "--input", f"{input_dir}/*.json", "--verbose"],
        capture_output=True,
    )
    return result.returncode == 0


def run_stats_report(input_dir: Path, output_dir: Path) -> bool:
    """Generate statistical reports."""
    print("[2/4] Generating statistical reports...")
    result = subprocess.run(
        [
            "python", "scripts/stage1_stats_report.py",
            "--input", f"{input_dir}/*.json",
            "--out-dir", str(output_dir),
            "--format", "all"
        ],
        capture_output=True,
    )
    return result.returncode == 0


def run_plotting(input_dir: Path, output_dir: Path) -> bool:
    """Generate plots."""
    print("[3/4] Generating plots...")
    result = subprocess.run(
        [
            "python", "scripts/plot_continual_learning_curves.py",
            "--input", f"{input_dir}/*.json",
            "--out-dir", str(output_dir),
            "--format", "png"
        ],
        capture_output=True,
    )
    return result.returncode == 0


def run_comparison(input_dir: Path, output_dir: Path) -> bool:
    """Compare methods."""
    print("[4/4] Comparing methods...")
    # Find all methods in input directory
    methods = {}
    from glob import glob
    for f in glob(f"{input_dir}/*.json"):
        path = Path(f)
        method = path.stem.rsplit("_seed", 1)[0] if "_seed" in path.stem else path.stem
        if method not in methods:
            methods[method] = []
        methods[method].append(f)

    if len(methods) < 2:
        print("  Warning: Need at least 2 methods to compare")
        return True

    cmd = ["python", "scripts/compare_methods.py", "--out-dir", str(output_dir)]
    for method, files in methods.items():
        cmd.extend(["--method", method] + files)

    result = subprocess.run(cmd, capture_output=True)
    return result.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch evaluation pipeline.")
    parser.add_argument("--input-dir", required=True, help="Input results directory")
    parser.add_argument("--output-dir", default="batch_reports", help="Output directory")
    parser.add_argument("--skip-validation", action="store_true", help="Skip validation step")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        print(f"Error: Input directory {input_dir} does not exist")
        return

    success = True

    if not args.skip_validation:
        success = run_validation(input_dir) and success

    success = run_stats_report(input_dir, output_dir / "stats") and success
    success = run_plotting(input_dir, output_dir / "plots") and success
    success = run_comparison(input_dir, output_dir / "comparison") and success

    if success:
        print(f"\n✓ Batch evaluation complete. Reports in {output_dir}")
    else:
        print(f"\n✗ Some steps failed. Check output above.")


if __name__ == "__main__":
    main()
