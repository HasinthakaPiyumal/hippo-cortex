#!/usr/bin/env python3
"""Check if all seeds have all tasks evaluated."""
import json
from pathlib import Path
from collections import defaultdict

results = defaultdict(list)
for f in Path('results').glob('*.json'):
    with open(f) as file:
        data = json.load(file)
    matrix = data.get('matrix', data)
    method = f.stem.rsplit('_seed', 1)[0]
    results[method].append(len(matrix))

for method, task_counts in results.items():
    if len(set(task_counts)) > 1:
        print(f"WARNING: {method} has inconsistent task counts: {set(task_counts)}")
    else:
        print(f"OK: {method} has {task_counts[0]} tasks x {len(task_counts)} seeds")
