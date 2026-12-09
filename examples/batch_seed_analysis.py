#!/usr/bin/env python3
"""Analyze per-seed variation in results."""
from pathlib import Path
import json

for f in Path('results').glob('*_seed*.json'):
    with open(f) as file:
        data = json.load(file)
    matrix = data.get('matrix', data)
    final_aa = sum(matrix[-1]) / len(matrix[-1])
    print(f"{f.stem}: AA={final_aa:.4f}")
