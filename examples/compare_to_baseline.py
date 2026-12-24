#!/usr/bin/env python3
"""Compare your method to a baseline."""
from scripts.stage1_stats_report import load_result_matrix, SeedMetrics
import numpy as np

baseline = []
method = []
for seed in [0, 10, 100]:
    r_b, _ = load_result_matrix(f"results/baseline_seed{seed}.json")
    r_m, _ = load_result_matrix(f"results/your_method_seed{seed}.json")
    baseline.append(SeedMetrics.from_result_matrix(r_b, seed).aa[-1])
    method.append(SeedMetrics.from_result_matrix(r_m, seed).aa[-1])

print(f"Baseline: {np.mean(baseline):.4f} ± {np.std(baseline, ddof=1):.4f}")
print(f"Your method: {np.mean(method):.4f} ± {np.std(method, ddof=1):.4f}")
print(f"Improvement: {(np.mean(method) - np.mean(baseline)):.4f}")
