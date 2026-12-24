#!/usr/bin/env python3
"""
Validate Stage 1 result matrices for correctness and completeness.

Checks:
- Lower-triangular structure
- Fraction vs percentage detection
- NaN/missing values
- Reasonable accuracy ranges
- Monotonicity constraints (optional)

Usage:
    python scripts/validate_results.py --input results/*.json --verbose
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List, Tuple


def validate_matrix(matrix: List[List[float]], strict: bool = False) -> Tuple[bool, List[str]]:
    """Validate result matrix structure and values."""
    errors = []
    warnings = []

    if not matrix or not isinstance(matrix, list):
        errors.append("Matrix must be a list")
        return False, errors

    num_tasks = len(matrix)
    if num_tasks < 1:
        errors.append("num_tasks must be >= 1")
        return False, errors

    # Check structure
    for i, row in enumerate(matrix):
        if not isinstance(row, list):
            errors.append(f"Row {i} is not a list")
            continue
        if len(row) != num_tasks:
            errors.append(f"Row {i} has {len(row)} elements, expected {num_tasks}")
            continue

        # Check values
        for j, val in enumerate(row):
            if j > i:  # Upper triangle should be NaN
                if val is not None and (isinstance(val, (int, float)) and val == val):
                    errors.append(f"Upper triangle [{i}][{j}] = {val} (should be NaN)")
            else:  # Lower triangle should be valid
                if val is None:
                    warnings.append(f"Lower triangle [{i}][{j}] is None")
                elif not isinstance(val, (int, float)):
                    errors.append(f"[{i}][{j}] = {val} (not a number)")
                elif val != val:  # NaN check
                    warnings.append(f"Lower triangle [{i}][{j}] is NaN")
                elif not (0.0 <= val <= 1.0):
                    if 0.0 <= val <= 100.0:
                        warnings.append(f"[{i}][{j}] = {val} (looks like percentage, not fraction)")
                    else:
                        errors.append(f"[{i}][{j}] = {val} (out of [0, 1] or [0, 100] range)")

    # Check completeness
    for i in range(num_tasks):
        for j in range(i + 1):
            val = matrix[i][j]
            if val is None or (isinstance(val, float) and val != val):
                warnings.append(f"Missing value at [{i}][{j}]")

    # Optional strict checks
    if strict:
        # Diagonal should be reasonably high (learning on new tasks)
        for i in range(num_tasks):
            if 0.0 <= matrix[i][i] <= 1.0 and matrix[i][i] < 0.1:
                warnings.append(f"Diagonal [{i}][{i}] = {matrix[i][i]:.2f} (suspiciously low)")

    return len(errors) == 0, errors + warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Stage 1 result matrices.")
    parser.add_argument("--input", nargs="+", help="Input JSON files (glob patterns)")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--strict", action="store_true", help="Strict validation mode")
    args = parser.parse_args()

    if not args.input:
        print("Usage: --input results/*.json")
        return

    from glob import glob
    all_valid = True
    for pattern in args.input:
        for file_path in glob(pattern):
            path = Path(file_path)
            try:
                with open(path) as f:
                    data = json.load(f)
                matrix = data.get("matrix", data) if isinstance(data, dict) else data
                valid, issues = validate_matrix(matrix, strict=args.strict)

                status = "[OK]" if valid else "[FAIL]"
                print(f"{status} {path.name}")

                if args.verbose and issues:
                    for issue in issues:
                        prefix = "  [E]" if "out of" in issue or "should be" in issue else "  [W]"
                        print(f"{prefix} {issue}")

                if not valid:
                    all_valid = False

            except Exception as e:
                print(f"[ERROR] {path.name}: {e}")
                all_valid = False

    exit(0 if all_valid else 1)


if __name__ == "__main__":
    main()
