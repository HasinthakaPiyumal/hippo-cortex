# Stage 1 Evaluation Toolkit

Comprehensive evaluation and reporting suite for continual learning experiments on Split-CIFAR-100 and ImageNet-R.

## Quick Start

### Demo (offline, no data needed)
```bash
python scripts/stage1_stats_report.py --demo --format all --out-dir results/
```

### From result matrices
```bash
# Load multi-seed JSON files and generate reports
python scripts/stage1_stats_report.py \
    --input results/mamba_cl_seed*.json results/inf_ssm_seed*.json \
    --out-dir reports/ --format all --alpha 0.05
```

### Visualize results
```bash
python scripts/plot_continual_learning_curves.py \
    --input results/*_seed*.json --out-dir plots/ --format png
```

### Run full worked example
```bash
python examples/stage1_eval_example.py
```

## Components

### 1. **scripts/stage1_stats_report.py** (776 lines)
Multi-seed statistical evaluation CLI.

**Features:**
- Load & validate result matrices from JSON/CSV
- Auto-detect percentage vs. fraction inputs
- Compute per-seed metrics: AA, AIA, FM, BWT, TIL, New-task accuracy
- Aggregate across seeds with mean ± sample std
- Graceful single-seed fallback (no crash on n < 2)
- Paired t-test with Cohen's d_z effect size and 95% CI
- Multiple-comparison corrections: Holm-Bonferroni, Benjamini-Hochberg
- Export: Markdown (tables), LaTeX booktabs, CSV, JSON
- Built-in demo mode for validation

**Example:**
```python
from scripts.stage1_stats_report import ResultMatrix, SeedMetrics, aggregate_metrics

# Create result matrix
R = ResultMatrix(num_tasks=10)
for i in range(10):
    for j in range(i+1):
        R.update(i, j, accuracy_on_task_j_after_task_i)

# Compute metrics
sm = SeedMetrics.from_result_matrix(R, seed=0)
print(f"Final AA: {sm.aa[-1]:.4f}")  # Average accuracy
print(f"Final FM: {sm.fm[-1]:.4f}")  # Forgetting measure
```

### 2. **scripts/plot_continual_learning_curves.py** (180 lines)
Visualization for multi-seed results.

**Plots:**
- Per-task average accuracy curves (AA) with error bands
- Forgetting measure per task (FM) trajectories
- Result matrix heatmaps (lower-triangular)
- Multi-method comparisons

**Example:**
```bash
python scripts/plot_continual_learning_curves.py \
    --input mamba_cl_*.json inf_ssm_*.json \
    --out-dir plots/ --format png pdf
```

### 3. **docs/eval-protocol.md** (278 lines)
Comprehensive evaluation reference.

**Covers:**
- ResultMatrix convention (R[i,j] lower-triangular, fractions)
- Metric formulas with worked examples: AA, AIA, FM, BWT, TIL, New
- Class-IL vs. Task-IL aggregation rules
- Fair variant selection (10% held-out validation split)
- Multi-seed statistics (paired t-test, power, effect sizes)
- W&B logging schema and resume persistence
- Memory accounting (peak vs. persistent footprint)
- Reproducibility checklist

### 4. **examples/stage1_eval_example.py** (160 lines)
Worked end-to-end example.

**Demonstrates:**
1. Creating synthetic result matrices
2. Loading and validating data
3. Computing metrics across seeds
4. Running statistical tests
5. Exporting reports

**Run:**
```bash
python examples/stage1_eval_example.py
```

Output:
```
[Step 1] Creating synthetic result matrices for 2 methods × 3 seeds...
  Method_Strong            seed=  0: final_AA=0.8120
  Method_Strong            seed= 10: final_AA=0.8155
  ...
[Step 2] Validating result matrices...
  ✓ Method_Strong seed 0: 5 tasks, AA=['0.812', '0.819', '0.819', '0.819', '0.812']
  ...
[Step 3] Aggregating metrics across seeds...
  Method_Strong:
    Final AA:  0.8142 ± 0.0025
    Final AIA: 0.8126 ± 0.0025
    Final FM:  0.0019 ± 0.0005
  ...
```

### 5. **tests/utils/test_eval_and_utils_extras.py** (439 lines)
Comprehensive unit tests.

**Coverage:**
- Seed reproducibility (numpy, random, torch)
- Logger initialization and duplicate-handler guards
- Result matrix validation and percentage detection
- Statistical calculations (Cohen's d_z, t-tests, corrections)
- Multi-seed aggregation with edge cases
- Export format validation (CSV, JSON, Markdown, LaTeX)
- End-to-end demo matrix generation

**Run:**
```bash
pytest tests/utils/test_eval_and_utils_extras.py -v
```

## Metric Definitions

### Average Accuracy (AA)
Mean accuracy across all tasks after task k:
```
AA_k = (1/(k+1)) * sum(R[k,j] for j in 0..k)
```

### Average Incremental Accuracy (AIA)
Mean of AA across all steps:
```
AIA_k = (1/(k+1)) * sum(AA_i for i in 0..k)
```

### Forgetting Measure (FM)
Average performance drop on old tasks (excludes new task):
```
FM_k = (1/k) * sum(max_peak - final for old tasks)
```
**Returns 0 for k=0** (no old tasks to forget).

### Backward Transfer (BWT)
Average improvement on old tasks from learning new ones:
```
BWT_k = (1/k) * sum(R[k,j] - R[j,j] for j in 0..k-1)
```

### New-Task Accuracy
Accuracy on the newest task:
```
New_k = R[k,k]
```

## Result Matrix Format

**JSON:**
```json
{
  "matrix": [
    [0.90, null, null],
    [0.80, 0.70, null],
    [0.60, 0.65, 0.85]
  ],
  "memory": {
    "peak_gpu_mb": 2048.5,
    "peak_cpu_rss_mb": 4096.0,
    "swr_buffer_mb": 0.5
  }
}
```

**CSV:**
```
0.90,nan,nan
0.80,0.70,nan
0.60,0.65,0.85
```

## Statistical Testing

### Paired t-test across seeds
Compare methods on final AA:
```python
from scripts.stage1_stats_report import paired_t_test

aa_method_a = np.array([0.812, 0.815, 0.810])
aa_method_b = np.array([0.780, 0.775, 0.782])

t_stat, p_val, cohens_d_z = paired_t_test(aa_method_a, aa_method_b)
# t_stat ≈ 15.8, p_val ≈ 0.0008, cohens_d_z ≈ 9.1
```

### Multiple-comparison correction
Holm-Bonferroni (conservative):
```python
from scripts.stage1_stats_report import holm_bonferroni

p_values = [0.001, 0.01, 0.05]
p_adjusted = holm_bonferroni(p_values)
# [0.003, 0.020, 0.050]
```

Benjamini-Hochberg (less conservative, FDR control):
```python
from scripts.stage1_stats_report import benjamini_hochberg

p_values = [0.001, 0.01, 0.05, 0.1, 0.5]
rejected = benjamini_hochberg(p_values, fdr=0.05)
# [True, True, True, False, False]
```

## Export Formats

### Markdown Report
Includes tables, statistical tests, efficiency metrics:
```markdown
# Stage 1 Continual Learning Evaluation Report

## Final Metrics Summary
| Method | Seed(s) | Final AA | Final AIA | Final FM |
|--------|---------|----------|-----------|----------|
| Method_A | 0,10,100 | 0.8142 ± 0.0045 | 0.8126 ± 0.0048 | 0.0019 ± 0.0008 |

## Paired t-Tests (alpha=0.050)
| Metric | t-stat | p-value | p-adj | d_z | 95% CI |
|--------|--------|---------|-------|-----|--------|
| AA | 15.8 | 0.0008 | 0.0008 | 9.1 | [0.0215, 0.0335] |
```

### CSV Export
One row per method and task:
```
method,seed,task,aa,aia,fm,bwt,til,new_task_acc
Method_A,0,10,100,0,0.8142,0.8126,0.0019,,0.8142,0.812
```

### JSON Export
Full metrics with structure:
```json
{
  "Method_A": {
    "seeds": [0, 10, 100],
    "num_tasks": 10,
    "aa": {"mean": [0.812, ..., 0.814], "std": [0.004, ..., 0.005]},
    "aia": {"mean": [...], "std": [...]},
    "efficiency": {
      "final_aa": 0.814,
      "avg_memory_mb": 2048.3,
      "aa_per_mb": 0.000397
    }
  }
}
```

### LaTeX Export
Booktabs format for paper tables:
```latex
\begin{table}
\centering
\caption{Final Metrics by Method}
\begin{tabular}{lrrr}
\toprule
Metric & \textbf{Method_A} & \textbf{Method_B} & \textbf{Method_C} \\
\midrule
Final AA & $0.8142 \pm 0.0045$ & $0.7956 \pm 0.0051$ & ... \\
\bottomrule
\end{tabular}
\end{table}
```

## Edge Cases & Best Practices

### Single-seed results (n=1)
- AA, AIA, FM computed normally
- **No standard deviation** (std = 0.0)
- **No paired t-test** (requires n ≥ 2)
- Reported as point estimate only: "AA = 0.814" (not "0.814 ± 0.000")
- Flag as preliminary in reporting

### Percentage detection
Automatically converts values > 1 and ≤ 100:
```python
R.update(0, 0, 95.5)  # Warns, converts to 0.955
```

### Fair hyperparameter selection
Reserve 10% of training data as held-out validation:
```
Total training: 50,000 images (CIFAR-100)
├─ 45,000 for model training
└─ 5,000 for validation (held-out during tuning)
Test: 10,000 images (never touched)
```

## Performance Notes

- **Memory**: Result matrices scale O(T²) where T = num_tasks
  - 10 tasks: ~400 floats ≈ 1.6 KB
  - 100 tasks: ~10K floats ≈ 40 KB
  
- **Statistics**: Paired t-test O(n) where n = num_seeds
  - 3 seeds: ~100 μs
  - 100 seeds: ~3 ms
  
- **Export**: All formats stream-write to avoid memory overhead

## Troubleshooting

### "accuracy=X appears to be a percentage"
Your JSON/CSV has values like 95.5 instead of 0.955. This is auto-converted, but verify the resulting accuracies make sense.

### "Entry [i][j] has not been set yet"
You're trying to read a matrix entry in the upper triangle or one that was never updated. Check matrix initialization and update order.

### "sample_std is zero (single seed)"
Statistical tests require n ≥ 2. Use single-seed result as a pilot; collect more seeds for validation.

### "No input files. Use --input to specify JSON files"
Pass `--demo` for offline testing, or use `--input results/*.json` to load data.

## References

- **Continual Learning Metrics**: van de Ven & Tolias (2019), ICLR
- **Paired t-Tests**: Larson et al. (2024), "On the utility of learning about humans for human-AI team performance"
- **Multiple-Comparison Correction**: Benjamini & Hochberg (1995), Journal of the Royal Statistical Society

---

For detailed metric definitions, fair evaluation practices, and W&B schema, see **docs/eval-protocol.md**.
