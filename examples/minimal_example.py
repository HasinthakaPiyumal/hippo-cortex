#!/usr/bin/env python3
"""Minimal example: load, aggregate, test, export."""
from pathlib import Path
from scripts.stage1_stats_report import (
    load_result_matrix, SeedMetrics, aggregate_metrics, paired_t_test
)
import numpy as np

# Load two methods
methods = {}
for method in ["method_a", "method_b"]:
    methods[method] = []
    for seed in [0, 10, 100]:
        try:
            R, _ = load_result_matrix(Path(f"results/{method}_seed{seed}.json"))
            sm = SeedMetrics.from_result_matrix(R, seed=seed)
            methods[method].append(sm)
        except FileNotFoundError:
            print(f"File not found: {method}_seed{seed}")

# Aggregate and compare
agg_a = aggregate_metrics(methods["method_a"], "Method A")
agg_b = aggregate_metrics(methods["method_b"], "Method B")

print(f"Method A: AA={agg_a.aa_mean[-1]:.4f} ± {agg_a.aa_std[-1]:.4f}")
print(f"Method B: AA={agg_b.aa_mean[-1]:.4f} ± {agg_b.aa_std[-1]:.4f}")

# Test
aa_a = np.array([sm.aa[-1] for sm in methods["method_a"]])
aa_b = np.array([sm.aa[-1] for sm in methods["method_b"]])
t, p, d_z = paired_t_test(aa_a, aa_b)
print(f"t={t:.3f}, p={p:.4f}, d_z={d_z:.3f}")
