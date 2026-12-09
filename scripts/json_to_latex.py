#!/usr/bin/env python3
"""Convert JSON results to LaTeX table."""
import json, sys
with open(sys.argv[1]) as f:
    data = json.load(f)
for method, metrics in data.items():
    aa = metrics['aa']['mean'][-1]
    fm = metrics['fm']['mean'][-1]
    print(f"{method} & {aa:.4f} & {fm:.4f} \\\\")
