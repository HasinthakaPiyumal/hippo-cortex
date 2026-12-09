#!/usr/bin/env python3
"""Normalize results to 0-1 range if needed."""
import json
from pathlib import Path

for f in Path('results').glob('*.json'):
    with open(f) as file:
        data = json.load(file)
    matrix = data.get('matrix', data)
    max_val = max(max(row) for row in matrix)
    if max_val > 1.0:
        print(f"WARNING: {f.stem} has max={max_val}")
