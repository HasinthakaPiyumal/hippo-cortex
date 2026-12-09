#!/usr/bin/env python3
"""Merge multiple result matrices into one."""
import json
from pathlib import Path
files = [Path(f) for f in __import__('sys').argv[1:]]
merged = {}
for f in files:
    with open(f) as file:
        data = json.load(file)
    method = f.stem.rsplit('_seed', 1)[0]
    if method not in merged:
        merged[method] = []
    merged[method].append(data.get('matrix', data))
print(json.dumps(merged, indent=2))
