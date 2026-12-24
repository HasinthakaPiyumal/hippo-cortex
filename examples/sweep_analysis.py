#!/usr/bin/env python3
"""Analyze sweep results across hyperparameters."""
from pathlib import Path

# Example: analyze different LR values
for lr_dir in Path('results').glob('lr_*'):
    if lr_dir.is_dir():
        lr = lr_dir.name.replace('lr_', '')
        files = list(lr_dir.glob('*.json'))
        print(f"LR {lr}: {len(files)} runs")
