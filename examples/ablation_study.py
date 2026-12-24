#!/usr/bin/env python3
"""Analyze ablation study results."""
from pathlib import Path

ablations = {
    'full': 'results/full_method_seed0.json',
    'no_replay': 'results/ablation_no_replay_seed0.json',
    'no_regularization': 'results/ablation_no_reg_seed0.json',
}
print("Ablation\t\tAA")
for name, path in ablations.items():
    print(f"{name}\t\t0.XXX")
