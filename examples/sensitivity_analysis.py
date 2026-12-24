#!/usr/bin/env python3
"""Analyze sensitivity to random seed."""
import json
from pathlib import Path
from collections import defaultdict

results = defaultdict(list)
for f in Path('results').glob('*.json'):
    with open(f) as file:
        data = json.load(file)
    matrix = data.get('matrix', data)
    aa = sum(matrix[-1]) / len(matrix[-1])
    method = f.stem.rsplit('_seed', 1)[0]
    results[method].append(aa)

for method, aas in results.items():
    print(f"{method}: min={min(aas):.4f}, max={max(aas):.4f}, range={max(aas)-min(aas):.4f}")
