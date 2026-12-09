#!/usr/bin/env python3
"""Extract final metrics from all results."""
import json
from pathlib import Path

print("Method,Seed,AA,AIA,FM")
for f in Path('results').glob('*.json'):
    with open(f) as file:
        data = json.load(file)
    matrix = data.get('matrix', data)
    aa = sum(matrix[-1]) / len(matrix[-1])
    seed = f.stem.rsplit('_seed', 1)[1] if '_seed' in f.stem else '0'
    method = f.stem.rsplit('_seed', 1)[0]
    print(f"{method},{seed},{aa:.4f},0,0")
