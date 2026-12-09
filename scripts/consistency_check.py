#!/usr/bin/env python3
"""Check consistency across different evaluation runs."""
import json
from pathlib import Path

print("Checking result matrix consistency...")
for f in Path('results').glob('*.json'):
    with open(f) as file:
        data = json.load(file)
    matrix = data.get('matrix', data)
    # Check lower triangular structure
    for i in range(len(matrix)):
        for j in range(i+1, len(matrix)):
            if matrix[i][j] is not None:
                print(f"ERROR: Upper triangle set in {f.stem}")
