# Troubleshooting Guide

Solutions to common issues.

## Import & Installation

### "ModuleNotFoundError: No module named 'numpy'"
```bash
pip install numpy scipy matplotlib pytest
```

### "No module named 'scripts.stage1_stats_report'"
Ensure you're in the repo root:
```bash
cd /path/to/hippo-cortex
python scripts/stage1_stats_report.py --demo
```

### "wandb not available" (warning)
Expected if wandb is not installed. Install to enable W&B export:
```bash
pip install wandb
wandb login
```

---

## Data Issues

### "accuracy=X appears to be percentage"
**Problem:** Input has values like 95.5 instead of 0.955

**Solution:** Input should be fractions (0–1). The toolkit auto-converts with a warning, but verify output is correct.

**Fix:**
```json
// Before
{"matrix": [[95.0, null], [90.0, 85.0]]}

// After (recommended)
{"matrix": [[0.95, null], [0.90, 0.85]]}
```

### "Entry [i][j] has not been set yet"
**Problem:** Accessing a matrix entry that wasn't updated

**Solution:** Ensure matrix is fully populated in lower triangle.

**Check:**
```python
from scripts.stage1_stats_report import ResultMatrix
R = ResultMatrix(num_tasks=5)
# MUST call R.update(i, j, acc) for all j <= i
for i in range(5):
    for j in range(i+1):
        R.update(i, j, 0.5)  # Dummy value
```

### "Matrix contains NaN in lower triangle"
**Problem:** Valid entries are missing (NaN where should be numbers)

**Solution:** Check data loading and ensure all tasks were evaluated.

### "Upper triangle not empty"
**Problem:** R[i][j] is set for j > i

**Solution:** Only lower-triangular (j ≤ i) should have values.

---

## Statistical Testing

### "sample_std is zero"
**Problem:** Only 1 seed or all seeds have identical values

**Solution:** 
- Collect more seeds (need n ≥ 2 for t-test)
- Check if data is duplicated
- For single seed: flag as pilot/exploratory

### "No paired t-test run"
**Problem:** Different number of seeds per method

**Solution:** Ensure all methods have the same seeds:
```bash
# Count seeds per method
ls results/mamba_cl_seed*.json | wc -l  # Should match
ls results/inf_ssm_seed*.json | wc -l   # Should match
```

### "p-value is 1.0"
**Problem:** Methods are identical (or variance is very low)

**Check:**
```python
import numpy as np
x = [0.812, 0.813, 0.812]
y = [0.812, 0.813, 0.812]
# If x == y, then p_value = 1.0 (no significant difference)
```

---

## Output & Export

### "No input files. Use --input to specify JSON files"
**Problem:** Forgot to specify input files

**Solution:**
```bash
# Wrong
python scripts/stage1_stats_report.py --format all

# Correct
python scripts/stage1_stats_report.py --input results/*.json --format all

# Or use demo
python scripts/stage1_stats_report.py --demo
```

### "Output file is empty"
**Problem:** No data loaded or processing failed silently

**Solution:** Check verbose output:
```bash
python scripts/validate_results.py --input results/*.json --verbose
```

### "Unicode encoding error on Windows"
**Problem:** Windows uses cp1252 encoding, toolkit outputs UTF-8

**Solution:** Already handled in toolkit, but if you see errors:
```python
# Your own code should use:
with open("file.txt", "w", encoding="utf-8") as f:
    f.write(text)
```

### "Cannot write to output directory"
**Problem:** Permission denied or directory doesn't exist

**Solution:**
```bash
mkdir -p reports/
python scripts/stage1_stats_report.py --input results/*.json --out-dir reports/
```

---

## File Format Issues

### "Failed to load JSON"
**Problem:** Malformed JSON file

**Solution:** Validate JSON:
```bash
python -m json.tool results/method_seed0.json > /dev/null
```

### "CSV has wrong columns"
**Problem:** CSV format not recognized

**Expected CSV format:**
```
0.90,nan,nan
0.80,0.70,nan
0.60,0.65,0.85
```

### "Matrix dimensions mismatch"
**Problem:** Different number of tasks per seed

**Solution:** All seeds must have same number of tasks:
```python
# Check
import json
files = ["seed0.json", "seed10.json", "seed100.json"]
for f in files:
    with open(f) as file:
        data = json.load(file)
    print(f"{f}: {len(data['matrix'])} tasks")
```

---

## Performance Issues

### "Script is slow on large matrices"
**Cause:** >100 tasks or >50 seeds

**Solution:**
- Use parallel processing:
  ```bash
  python -m multiprocessing scripts/validate_results.py --input results/*.json
  ```
- Process in batches:
  ```bash
  for dir in results/*/; do
      python scripts/stage1_stats_report.py --input "$dir/*.json" --out-dir "${dir}_reports/"
  done
  ```

### "Memory usage high"
**Cause:** Loading all seeds at once

**Solution:** Stream-process:
```python
from pathlib import Path
from glob import glob
from scripts.stage1_stats_report import load_result_matrix

for file in glob("results/*.json"):
    R, mem = load_result_matrix(Path(file))
    # Process R
    del R  # Free memory
```

---

## W&B Integration

### "wandb: ERROR Failed to initialize"
**Problem:** Not logged in or API key missing

**Solution:**
```bash
wandb login
# Enter API key from https://wandb.ai/authorize
```

### "Dry-run shows nothing"
**Problem:** Using `--dry-run` correctly shows what would happen

**To actually upload:**
```bash
python scripts/export_to_wandb.py --input results/*.json
# Remove --dry-run flag
```

---

## Validation Issues

### "Lower triangle set" error
**Problem:** Trying to validate matrix with upper entries set

**Solution:** Only lower-triangular should be populated:
```python
# Check structure
from scripts.stage1_stats_report import ResultMatrix
R = ResultMatrix(num_tasks=3)
# Only update lower triangle
R.update(0, 0, 0.90)
R.update(1, 0, 0.80)
R.update(1, 1, 0.70)
# NOT: R.update(0, 1, ...)
```

### "Validation fails but data looks correct"
**Solution:** Run validation with verbose:
```bash
python scripts/validate_results.py --input results/*.json --verbose --strict
```

---

## Getting Help

1. Check [docs/FAQ.md](FAQ.md) for conceptual questions
2. Check [docs/API_REFERENCE.md](API_REFERENCE.md) for API docs
3. Run with `--help`:
   ```bash
   python scripts/stage1_stats_report.py --help
   ```
4. Try demo mode (offline):
   ```bash
   python scripts/stage1_stats_report.py --demo
   ```
5. Enable verbose output:
   ```bash
   python scripts/validate_results.py --input results/*.json --verbose
   ```

---

**Still stuck?** Review `docs/BEST_PRACTICES.md` for workflow examples.
