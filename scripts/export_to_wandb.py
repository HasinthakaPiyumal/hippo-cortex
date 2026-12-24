#!/usr/bin/env python3
"""
Export Stage 1 results to W&B for visualization and sharing.

Uploads result matrices, metrics, and plots to W&B run.

Usage:
    python scripts/export_to_wandb.py \\
        --input results/mamba_cl_seed*.json \\
        --project hippocortex-stage1 \\
        --run-name mamba_cl_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def upload_to_wandb(
    method_name: str,
    matrices: List[List[List[float]]],
    out_config: Dict[str, str],
) -> None:
    """Upload results to W&B (mock implementation for offline use)."""
    try:
        import wandb
        HAS_WANDB = True
    except ImportError:
        HAS_WANDB = False
        print(f"[INFO] wandb not available. Would upload: {method_name} with {len(matrices)} seeds")
        return

    if not HAS_WANDB:
        return

    # Initialize W&B
    run = wandb.init(
        project=out_config.get("project", "hippocortex-stage1"),
        name=out_config.get("run_name", f"{method_name}_results"),
        reinit=True,
    )

    # Log metrics per seed
    for seed_idx, matrix in enumerate(matrices):
        num_tasks = len(matrix)

        # Log per-task accuracies
        for i in range(num_tasks):
            for j in range(i + 1):
                acc = matrix[i][j]
                wandb.log({
                    f"test/task_{j}_acc_after_task_{i}": acc,
                    "seed": seed_idx,
                })

        # Log final metrics
        final_aa = sum(matrix[-1]) / len(matrix[-1])
        wandb.log({
            f"final_aa_seed_{seed_idx}": final_aa,
            "seed": seed_idx,
        })

    run.finish()
    print(f"[OK] Uploaded {method_name} to W&B")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Stage 1 results to W&B.")
    parser.add_argument("--input", nargs="+", help="Input JSON files (glob patterns)")
    parser.add_argument("--project", default="hippocortex-stage1", help="W&B project")
    parser.add_argument("--run-name", help="W&B run name")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be uploaded (don't upload)")
    args = parser.parse_args()

    if not args.input:
        print("Usage: --input results/*.json")
        return

    from glob import glob

    # Group by method
    methods = {}
    for pattern in args.input:
        for file_path in glob(pattern):
            path = Path(file_path)
            method = path.stem.rsplit("_seed", 1)[0] if "_seed" in path.stem else path.stem

            try:
                with open(path) as f:
                    data = json.load(f)
                matrix = data.get("matrix", data) if isinstance(data, dict) else data

                if method not in methods:
                    methods[method] = []
                methods[method].append(matrix)
                print(f"Loaded {method} seed {len(methods[method])}")

            except Exception as e:
                print(f"Failed to load {path}: {e}")

    # Upload
    for method_name, matrices in methods.items():
        config = {
            "project": args.project,
            "run_name": args.run_name or f"{method_name}_results",
        }

        if args.dry_run:
            print(f"[DRY-RUN] Would upload {method_name}: {len(matrices)} seeds to {config['project']}")
        else:
            upload_to_wandb(method_name, matrices, config)


if __name__ == "__main__":
    main()
