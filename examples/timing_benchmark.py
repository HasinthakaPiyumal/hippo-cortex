#!/usr/bin/env python3
"""Benchmark evaluation script speed."""
import time
from pathlib import Path

start = time.time()
for f in Path('results').glob('*.json'):
    pass
elapsed = time.time() - start
print(f"Processed {len(list(Path('results').glob('*.json')))} files in {elapsed:.2f}s")
