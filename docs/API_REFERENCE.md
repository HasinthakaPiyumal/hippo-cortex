# API Reference

## Module: scripts.stage1_stats_report

### Classes

#### ResultMatrix
Result matrix R[i, j] with lower-triangular validation.

```python
from scripts.stage1_stats_report import ResultMatrix

R = ResultMatrix(num_tasks=10)
R.update(0, 0, 0.90)  # Accuracy on task 0 after task 0
R.update(1, 0, 0.80)  # Accuracy on task 0 after task 1
acc = R.get(1, 0)     # 0.80

# Validate structure
valid, errors = R.validate()
```

#### SeedMetrics
Metrics for a single seed.

```python
from scripts.stage1_stats_report import SeedMetrics

sm = SeedMetrics.from_result_matrix(R, seed=0)
print(sm.aa[-1])    # Final AA
print(sm.aia[-1])   # Final AIA
print(sm.fm[-1])    # Final FM
print(sm.bwt[-1])   # Final BWT (None if not applicable)
```

#### AggregatedMetrics
Multi-seed aggregation with mean and std.

```python
from scripts.stage1_stats_report import aggregate_metrics

agg = aggregate_metrics([sm1, sm2, sm3], "Method_A")
print(agg.aa_mean)    # List of mean AA per task
print(agg.aa_std)     # List of std per task
```

### Functions

#### compute_aa(R, k) → float
Average accuracy after task k.

```python
aa_k = compute_aa(R, k)
# AA_k = (1/(k+1)) * sum(R[k][j] for j in 0..k)
```

#### compute_aia(R, k) → float
Average incremental accuracy through task k.

```python
aia_k = compute_aia(R, k)
# AIA_k = (1/(k+1)) * sum(AA_i for i in 0..k)
```

#### compute_fm(R, k) → float
Forgetting measure for old tasks up to task k.

```python
fm_k = compute_fm(R, k)
# FM_k = (1/k) * sum(max_peak - final for old tasks)
# Returns 0.0 for k=0
```

#### paired_t_test(x, y) → (float, float, float)
Paired t-test comparing two methods.

```python
t_stat, p_val, cohens_d_z = paired_t_test(
    np.array([0.812, 0.815, 0.810]),  # Method A
    np.array([0.780, 0.775, 0.782])   # Method B
)
# Returns: t-statistic, p-value, Cohen's d_z effect size
```

#### holm_bonferroni(p_values) → List[float]
Holm-Bonferroni multiple-comparison correction.

```python
p_adj = holm_bonferroni([0.001, 0.01, 0.05])
# Conservative FWER control
```

#### benjamini_hochberg(p_values, fdr=0.05) → List[bool]
Benjamini-Hochberg FDR control.

```python
rejected = benjamini_hochberg([0.001, 0.01, 0.05], fdr=0.05)
# Returns: [True, True, False] (or similar)
```

### Export Functions

#### export_markdown(all_agg, alpha, out_path, pairwise_stats=None) → None
Export Markdown report.

```python
export_markdown(
    {"Method_A": agg_a, "Method_B": agg_b},
    alpha=0.05,
    out_path=Path("report.md"),
    pairwise_stats=stats_dict
)
```

#### export_csv(all_agg, out_path) → None
Export CSV with one row per method and task.

```python
export_csv(all_agg, Path("report.csv"))
```

#### export_json(all_agg, out_path) → None
Export JSON with full metrics structure.

```python
export_json(all_agg, Path("report.json"))
```

#### export_latex(all_agg, alpha, out_path, pairwise_stats=None) → None
Export LaTeX booktabs table.

```python
export_latex(all_agg, alpha=0.05, out_path=Path("report.tex"))
```

---

## Module: scripts.plot_continual_learning_curves

### Functions

#### plot_accuracy_curves(methods_data, out_path) → None
Plot AA curves for all methods.

```python
from scripts.plot_continual_learning_curves import plot_accuracy_curves

methods_data = {
    "Method_A": [("seed_0", [0.90, 0.85, ...]), ...],
    "Method_B": [("seed_0", [0.85, 0.80, ...]), ...]
}
plot_accuracy_curves(methods_data, Path("accuracy.png"))
```

#### plot_forgetting_curves(methods_data, out_path) → None
Plot FM trajectories for all methods.

```python
from scripts.plot_continual_learning_curves import plot_forgetting_curves

plot_forgetting_curves(methods_data, Path("forgetting.png"))
```

#### plot_heatmap(matrix, method_name, out_path) → None
Plot result matrix as heatmap.

```python
from scripts.plot_continual_learning_curves import plot_heatmap

plot_heatmap(result_matrix, "Method_A", Path("heatmap.png"))
```

---

## Command-Line Interfaces

### stage1_stats_report.py

```bash
python scripts/stage1_stats_report.py [options]

Options:
  --input FILE [FILE ...]         Input JSON/CSV files (glob patterns)
  --out-dir DIR                   Output directory (default: .)
  --alpha FLOAT                   Significance level (default: 0.05)
  --format {md,latex,csv,json,all} Export format (default: md)
  --demo                          Run offline demo with synthetic data
  --help                          Show this help
```

### plot_continual_learning_curves.py

```bash
python scripts/plot_continual_learning_curves.py [options]

Options:
  --input FILE [FILE ...]         Input JSON files (glob patterns)
  --out-dir DIR                   Output directory (default: .)
  --format {png,pdf,both}         Output format (default: png)
  --help                          Show this help
```

### compare_methods.py

```bash
python scripts/compare_methods.py [options]

Options:
  --method NAME FILE [FILE ...]   Method name and input files (repeatable)
  --out-dir DIR                   Output directory (default: .)
  --format {md,latex,both}        Output format (default: md)
  --help                          Show this help
```

### validate_results.py

```bash
python scripts/validate_results.py [options]

Options:
  --input FILE [FILE ...]         Input JSON files (glob patterns)
  --verbose                       Verbose output
  --strict                        Strict validation mode
  --help                          Show this help
```

### export_to_wandb.py

```bash
python scripts/export_to_wandb.py [options]

Options:
  --input FILE [FILE ...]         Input JSON files (glob patterns)
  --project STR                   W&B project (default: hippocortex-stage1)
  --run-name STR                  W&B run name
  --dry-run                       Show what would be uploaded
  --help                          Show this help
```

---

## Data Structures

### ResultMatrix (JSON)

```json
{
  "matrix": [
    [0.90, null, null],
    [0.80, 0.70, null],
    [0.60, 0.65, 0.85]
  ],
  "metadata": {
    "method": "mamba_cl",
    "seed": 0,
    "num_tasks": 3,
    "dataset": "split_cifar100"
  },
  "memory": {
    "peak_gpu_mb": 2048.5,
    "peak_cpu_rss_mb": 4096.0,
    "swr_buffer_mb": 0.5
  }
}
```

### Statistics Report (JSON)

```json
{
  "Method_A": {
    "seeds": [0, 10, 100],
    "num_tasks": 10,
    "aa": {
      "mean": [0.90, 0.85, ...],
      "std": [0.01, 0.02, ...]
    },
    "aia": {"mean": [...], "std": [...]},
    "fm": {"mean": [...], "std": [...]},
    "efficiency": {
      "final_aa": 0.814,
      "avg_memory_mb": 2048.3,
      "aa_per_mb": 0.000397
    }
  }
}
```

---

## Constants & Defaults

| Setting | Default | Range |
|---------|---------|-------|
| alpha (significance level) | 0.05 | (0, 1) |
| num_tasks (validation) | 1–100 | 1+ |
| accuracies | fractions | [0, 1] or [0, 100] |
| seeds (minimum) | 1 | 1+ (3+ for validation) |
| confidence level | 95% | (0, 100) |

---

**See also:** `docs/EVALUATION_TOOLKIT.md` for examples and workflows.
