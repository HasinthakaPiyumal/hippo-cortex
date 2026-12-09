#!/usr/bin/env python3
"""Filter results by seed range."""
import json, sys
from pathlib import Path
seed_min, seed_max = int(sys.argv[1]), int(sys.argv[2])
for f in Path('results').glob('*.json'):
    seed = int(f.stem.rsplit('_seed', 1)[1]) if '_seed' in f.stem else 0
    if seed_min <= seed <= seed_max:
        print(f)
