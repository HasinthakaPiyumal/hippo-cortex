#!/usr/bin/env python3
"""Plot per-task accuracies."""
import json
from pathlib import Path

for f in Path('results').glob('*_seed0.json'):
    with open(f) as file:
        matrix = json.load(file).get('matrix')
    for j in range(len(matrix)):
        accs = [matrix[i][j] for i in range(j, len(matrix))]
        print(f"Task {j}: {' '.join(f'{a:.3f}' for a in accs)}")
