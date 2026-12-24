# Best Practices for Stage 1 Evaluation

Proven workflows and conventions.

## Experiment Design

### Seed Selection
Choose **3+ distinct seeds** spread across a wide range:
```python
seeds = [0, 10, 100]      # Good: spread out
seeds = [0, 1, 2]         # Weak: too close
seeds = [42]              # Avoid: single seed (pilot only)
```

**Why:** Catches method-specific variance and lucky/unlucky runs.

### Validation Split
Reserve 10% of training data as held-out validation:
```
Total training: 50,000 (CIFAR-100)
├─ Training: 45,000 (model training)
└─ Validation: 5,000 (hyperparameter selection)
Test: 10,000 (never touched during tuning)
```

**Never** use test data for hyperparameter selection, ensemble voting, or model selection.

### Result Matrix Format
Always use **fractions, not percentages**:
```json
✓ R[0][0] = 0.90    (Correct)
✗ R[0][0] = 90      (Wrong - will be auto-converted with warning)
```

Name files consistently:
```
method_seed0.json
method_seed10.json
method_seed100.json
```

## Evaluation Protocol

### Class-IL vs Task-IL
- **Class-IL (shared head)**: Single classifier over all classes, task ID unknown at test
  - Metric: AA, AIA, FM
- **Task-IL (per-task head)**: One head per task, task ID known at test
  - Metric: TIL (usually higher than AA)

**Report both if applicable.** Report matrices separately.

### Fair Comparisons
When comparing methods A vs B:
1. **Same seeds**: Use identical seeds across both methods
2. **Same dataset split**: Same task-to-class assignments
3. **Same hardware**: GPU/CPU setup affects memory and runtime
4. **Same data augmentation**: Preprocessing must be identical

## Statistical Testing

### Sample Sizes
```
n=1   : No test (pilot/exploratory only)
n=2   : Very low power, avoid
n=3   : Low power (~50%), OK for quick validation
n=5   : Moderate power (~70%)
n=10+ : Good power (>80%)
```

### Multiple Comparisons
If comparing K methods:
- **K ≤ 5**: Use Holm-Bonferroni (conservative)
- **K > 5**: Use Benjamini-Hochberg (balanced)
- **Single comparison**: No correction needed

### Effect Size Interpretation
Cohen's d_z for paired differences:
```
|d_z| < 0.2  : Small effect
0.2–0.5     : Small-to-medium
0.5–0.8     : Medium
> 0.8       : Large
```

## Reporting

### Minimal Report
For publication, include:
1. **Result matrices** (lower-triangular, fractions)
2. **Final metrics**: AA, AIA, FM per method
3. **Num seeds** and seed values
4. **Statistical test** (if n ≥ 2): t-stat, p-value, d_z, CI
5. **Data split**: train/val/test sizes and protocols

### Export Checklist
Before publishing:
- [ ] Matrix is lower-triangular (upper = NaN)
- [ ] Accuracies are fractions (0–1)
- [ ] At least 3 seeds for validation experiments
- [ ] 10% held-out validation split used
- [ ] No test-set leakage
- [ ] Statistical test has n ≥ 2 (or n=1 flagged as pilot)
- [ ] Effect size (Cohen's d_z) reported
- [ ] 95% CI on differences reported
- [ ] Multiple-comparison correction applied
- [ ] W&B run IDs logged (for reproducibility)

## Common Pitfalls

### Pitfall 1: Test Set Leakage
❌ Select hyperparameters on test accuracy  
✓ Select on held-out validation (10% of training)

### Pitfall 2: Different Augmentation per Method
❌ Method A uses RandAugment, Method B doesn't  
✓ Both use identical augmentation pipeline

### Pitfall 3: Cherry-Picked Seeds
❌ Report only the 3 best-performing seeds from 10 runs  
✓ Pre-register seed set, report all results

### Pitfall 4: Single Seed as "Final"
❌ Report n=1 result as main finding  
✓ Use n=1 as pilot, collect n ≥ 3 for validation

### Pitfall 5: Confusion on FM
❌ Compute forgetting including the new task  
✓ FM excludes the newest task (definition: Eq. 41)

### Pitfall 6: p-value Hacking
❌ Run test on many metrics, report only significant ones  
✓ Pre-specify metrics, apply multiple-comparison correction

## W&B Logging Schema

Standardize across runs:
```python
wandb.log({
    "AA": 0.814,
    "AIA": 0.812,
    "FM": 0.015,
    "test/class_0_acc": 0.90,  # Per-task
    "test/class_1_acc": 0.85,
    # ...
})
```

**Benefits:**
- Easy comparison dashboard
- Reproducible run linking
- Automated archival

## Directory Structure

```
results/
├── mamba_cl_seed0.json
├── mamba_cl_seed10.json
├── mamba_cl_seed100.json
├── inf_ssm_seed0.json
├── inf_ssm_seed10.json
└── inf_ssm_seed100.json

reports/
├── stats_report.md
├── stats_report.csv
├── stats_report.json
└── stats_report.tex

plots/
├── accuracy_curves.png
├── forgetting_curves.png
└── heatmap_mamba_cl_seed0.png
```

## Automation

### Script Pipeline
```bash
# 1. Validate data
python scripts/validate_results.py --input results/*.json

# 2. Generate reports
python scripts/stage1_stats_report.py --input results/*.json --format all --out-dir reports/

# 3. Create plots
python scripts/plot_continual_learning_curves.py --input results/*.json --out-dir plots/

# 4. Compare methods
python scripts/compare_methods.py --method mamba_cl results/mamba_cl_*.json --method inf_ssm results/inf_ssm_*.json --out-dir comparison/

# 5. Export to W&B (optional)
python scripts/export_to_wandb.py --input results/*.json
```

### Makefile Example
```makefile
.PHONY: validate report plot compare clean

validate:
	python scripts/validate_results.py --input results/*.json --verbose

report:
	python scripts/stage1_stats_report.py --input results/*.json --format all --out-dir reports/

plot:
	python scripts/plot_continual_learning_curves.py --input results/*.json --out-dir plots/

compare:
	python scripts/compare_methods.py --method mamba_cl results/mamba_cl_*.json --method inf_ssm results/inf_ssm_*.json --out-dir comparison/

all: validate report plot compare

clean:
	rm -rf reports/ plots/ comparison/
```

---

**Rule of thumb:** If you wouldn't be comfortable explaining your choices to a reviewer, reconsider. 🎯
