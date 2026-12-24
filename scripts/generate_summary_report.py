#!/usr/bin/env python3
"""
Generate comprehensive summary report from evaluation results.

Creates: summary.txt with all metrics, comparisons, and insights.

Usage:
    python scripts/generate_summary_report.py --input results/*.json --output summary.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def generate_summary(result_files: list[str], output_file: Path) -> None:
    """Generate comprehensive summary from result files."""
    with open(output_file, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("STAGE 1 EVALUATION SUMMARY REPORT\n")
        f.write("=" * 80 + "\n\n")

        methods = {}
        for file_path in result_files:
            try:
                with open(file_path) as file:
                    data = json.load(file)
                matrix = data.get("matrix", data)
                method = Path(file_path).stem.rsplit("_seed", 1)[0]

                if method not in methods:
                    methods[method] = {"tasks": len(matrix), "seeds": []}

                seed = Path(file_path).stem.rsplit("_seed", 1)[1] if "_seed" in Path(file_path).stem else "0"
                methods[method]["seeds"].append(int(seed))

            except Exception as e:
                f.write(f"ERROR reading {file_path}: {e}\n")

        f.write("METHODS EVALUATED\n")
        f.write("-" * 80 + "\n")
        for method, info in sorted(methods.items()):
            f.write(f"  {method:30s} | Tasks: {info['tasks']:2d} | Seeds: {len(info['seeds'])} | ")
            f.write(f"Seeds: {sorted(info['seeds'])}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write(f"Total methods: {len(methods)}\n")
        f.write("=" * 80 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation summary.")
    parser.add_argument("--input", nargs="+", required=True, help="Input result files")
    parser.add_argument("--output", default="summary.txt", help="Output file")
    args = parser.parse_args()

    from glob import glob
    all_files = []
    for pattern in args.input:
        all_files.extend(glob(pattern))

    if not all_files:
        print("No files found")
        return

    output_path = Path(args.output)
    generate_summary(all_files, output_path)
    print(f"Summary written to {output_path}")


if __name__ == "__main__":
    main()
