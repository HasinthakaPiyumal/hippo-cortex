# Stage 1 Evaluation Protocol and Metrics

## ResultMatrix Convention

The core representation of continual learning performance is `ResultMatrix`, denoted `R[i, j]`:

- **R[i, j]** = accuracy on task j's test set after training through task i (class-averaged, 0–1 fraction)
- **Lower-triangular**: only R[i, j] with j ≤ i are valid; upper triangle must be NaN
- **Fraction, not percentage**: accuracies must satisfy 0 ≤ accuracy ≤ 1

### Fraction-vs-Percentage Detection

When loading from JSON/CSV, `scripts/stage1_stats_report.py` automatically detects and converts values > 1 and ≤ 100 to fractions with a warning. Values > 100 are rejected.

```python
# Automatic detection in ResultMatrix.update():
if accuracy > 1.0 and accuracy <= 100.0:
    accuracy = accuracy / 100.0  # Convert 95.5 → 0.955
    warnings.warn(f"accuracy={accuracy} appears to be a percentage...")
```

## Metric Formulas

### Average Accuracy (AA)

**Definition**: Mean accuracy across all tasks seen up to and including task k.

$$\text{AA}_k = \frac{1}{k+1} \sum_{j=0}^{k} R[k, j]$$

**Interpretation**: The average performance immediately after finishing task k. High AA indicates strong retention of old tasks and learning of the new task.

**Example** (k=2):
- R[2, 0] = 0.60 (old task 0)
- R[2, 1] = 0.65 (old task 1)
- R[2, 2] = 0.85 (new task 2)
- AA₂ = (0.60 + 0.65 + 0.85) / 3 = **0.700**

### Average Incremental Accuracy (AIA)

**Definition**: Mean of AA across all intermediate task-learning steps.

$$\text{AIA}_k = \frac{1}{k+1} \sum_{i=0}^{k} \text{AA}_i$$

**Interpretation**: Summarizes learning progress across the entire sequence. Smoother learning yields higher AIA.

**Example** (continuing):
- AA₀ = 0.90
- AA₁ = 0.75
- AA₂ = 0.70
- AIA₂ = (0.90 + 0.75 + 0.70) / 3 = **0.783**

### Forgetting Measure (FM)

**Definition**: Average performance drop on old tasks from their peak to the final assessment.

$$\text{FM}_k = \begin{cases}
0 & \text{if } k = 0 \\
\frac{1}{k} \sum_{j=0}^{k-1} \left( \max_{i \in [j, k)} R[i, j] - R[k, j] \right) & \text{if } k \geq 1
\end{cases}$$

**Why exclude the newest task?** Task k is new and has not been trained yet; including R[k, k] in the final row would conflate new learning with old-task retention.

**Interpretation**: Lower FM is better (less forgetting). FM = 0 means no degradation on old tasks.

**Example** (k=2):
- Task 0: peak = max(0.90, 0.80, 0.60) = 0.90, final = 0.60, drop = 0.30
- Task 1: peak = max(0.70, 0.65) = 0.70, final = 0.65, drop = 0.05
- FM₂ = (0.30 + 0.05) / 2 = **0.175**

### Backward Transfer (BWT)

**Definition**: Average improvement (or degradation) on old tasks caused by learning new tasks.

$$\text{BWT}_k = \begin{cases}
\text{undefined} & \text{if } k = 0 \\
\frac{1}{k} \sum_{j=0}^{k-1} \left( R[k, j] - R[j, j] \right) & \text{if } k \geq 1
\end{cases}$$

**Interpretation**:
- **BWT > 0**: positive transfer (learning new tasks helps old tasks)
- **BWT < 0**: catastrophic forgetting (learning new tasks hurts old tasks)
- **BWT ≈ 0**: neutral transfer

**Example** (k=2):
- Task 0: R[2, 0] - R[0, 0] = 0.60 - 0.90 = -0.30
- Task 1: R[2, 1] - R[1, 1] = 0.65 - 0.70 = -0.05
- BWT₂ = (-0.30 + -0.05) / 2 = **-0.175**

### Task-aware Incremental Learning (TIL)

**Definition**: Equivalent to AA; task identity is known at test time.

$$\text{TIL}_k = \text{AA}_k$$

**Usage**: When comparing class-IL vs. Task-IL settings, TIL provides the Task-IL result (per-task test heads), while AA provides Class-IL (shared head).

### New-Task Accuracy

**Definition**: Accuracy on the newest task (task k) after learning it.

$$\text{New}_k = R[k, k]$$

**Interpretation**: Measures single-task learning performance without interference from old tasks or the continual-learning setup.

## Class-IL vs. Task-IL Evaluation

### Class-IL (Class-Incremental Learning)

- **Test protocol**: Shared classification head over all classes
- **Metric**: AA, AIA, FM computed on the full matrix R
- **Result**: Single shared-head accuracy row

### Task-IL (Task-Incremental Learning)

- **Test protocol**: Per-task classification head; task identity known at test time
- **Metric**: TIL = AA (computed identically, same matrix R)
- **Result**: Often higher than Class-IL due to task-identity oracle at test time

**Fair Reporting**: Report both methods and their matrices separately, never mix them in a single R.

## Fair Variant Selection Protocol

To prevent test-set leakage when tuning hyperparameters:

1. **Split**: Reserve 10% of training data as a held-out validation set (before task split)
2. **Tune on validation**: Select hyperparameters using validation accuracy, not test accuracy
3. **Report test**: Publish only the final test-set accuracy with frozen hyperparameters
4. **Avoid**: Cross-validation on the test set, ensemble selection on test, or any optimization loop touching test data

**Example**:
```
CIFAR-100: 50,000 training images
├─ 45,000 for model training
└─ 5,000 for validation (held-out during task learning)
Test set: 10,000 images (never touched during tuning)
```

## Multi-Seed Statistical Testing

### Power and Sample Size

For paired t-tests across seeds:

- **3 seeds (n=3)**: Low power (~50% at α=0.05, medium effect). Use for exploratory comparison only.
- **5 seeds (n=5)**: Moderate power (~70%).
- **10+ seeds (n≥10)**: Good power (>80%).

**Single-seed caveat**: No statistical test is valid with n=1. Report point estimates only; flag as preliminary.

### Procedure

1. **Paired t-test**: Compare each method on the final AA across seeds
   ```
   t = mean(method_A - method_B) / (std(differences) / √n)
   p_value = 2 * P(T > |t|) with df = n-1
   ```

2. **Effect size (Cohen's d_z)**:
   ```
   d_z = mean(differences) / std(differences)
   ```
   Interpretation: |d_z| < 0.2 (small), 0.2–0.5 (small–medium), > 0.8 (large)

3. **Confidence interval** (95%):
   ```
   CI = mean(diff) ± t_critical * SE(diff)
   ```

4. **Multiple-comparison correction**:
   - **Holm-Bonferroni**: Conservative; use for K ≤ 5 comparisons
   - **Benjamini-Hochberg**: Less conservative; use for K > 5 comparisons
   - Reject hypothesis if adjusted p-value < α (default α = 0.05)

### Example

Comparing two methods across 3 seeds (seed 0, 10, 100):

| Seed | Method A AA | Method B AA | Diff |
|------|-------------|-------------|------|
| 0    | 0.712      | 0.698       | +0.014 |
| 10   | 0.721      | 0.705       | +0.016 |
| 100  | 0.718      | 0.702       | +0.016 |

```
mean(diff) = 0.0153
std(diff) = 0.0012
t = 0.0153 / (0.0012 / √3) = 22.3
p ≈ 0.0005 (very strong evidence)
d_z ≈ 12.7 (extremely large effect)
CI = [0.0145, 0.0161]
```

After Holm-Bonferroni (K=2 comparisons, α=0.05):
- p_adj = 0.0005 × 2 = 0.001 → still reject (Method A ≠ Method B)

## W&B Logging Schema

### Project and Run Naming

- **Project**: `hippocortex-stage1`
- **Entity**: User/organization (e.g., `hasinthakapiyumal-uok`)
- **Run name**: Task and seed (e.g., `mamba_cl_seed0`, `inf_ssm_seed42`)

### Metric Keys

Standardized across runs for benchmarking:

**Common metrics (all methods)**:
```
AA                 (float) Final Average Accuracy
AIA                (float) Final Average Incremental Accuracy
FM                 (float) Final Forgetting Measure
test/class_<i>_acc (float) Per-task accuracies (i = 0 .. num_tasks-1)
```

**Method-specific metrics**:
```
# Mamba-CL
class_inc_last_acc  (float) Alias for AA
class_inc_last_forg (float) Alias for FM

# inf-SSM
TIL_AA             (float) Task-IL average accuracy (should equal AA)
task_<i>_acc       (float) Per-task accuracies (alternative naming)
```

### Resume Support

W&B run IDs are persisted in `{checkpoint_dir}/wandb_run_id.txt`. On resume:
```python
with open(run_id_file) as f:
    run_id = f.read().strip()
wandb.init(id=run_id, resume='allow', ...)
```

This ensures multi-task experiments land in the same W&B run across Kaggle sessions.

## Memory Accounting Guide

### Measurement Methods

**MemoryTracker (peak usage)**:
- GPU: `torch.cuda.max_memory_allocated()` (HBM allocated bytes)
- CPU: `psutil.Process().memory_info().rss` (resident set size)
- Returned as MB; track task-by-task deltas via `task_gpu_deltas_mb`, etc.

**StatsBuffer / SWRBuffer (persistent footprint)**:
- Logged per method: `swr_buffer_mb` (for StatsBuffer or SWRGenerator)
- Grows with number of tasks; must remain O(T × d_model), not O(T × n_samples)

### Efficiency Metric

```
Efficiency = final_AA / peak_total_memory_mb
Units: accuracy points per MB
```

Higher is better (more learning per unit memory).

## Reproducibility Checklist

Before submitting results:

- [ ] All seeds are distinct (e.g., 0, 10, 100 or 42, 123, 999)
- [ ] Matrix is lower-triangular with no NaN in lower triangle
- [ ] Accuracies are fractions (0–1), never percentages (0–100)
- [ ] W&B run ID persisted for multi-task resume support
- [ ] Validation split (10%) held out during hyperparameter tuning
- [ ] Test set never used in tuning or model selection
- [ ] Memory snapshots logged at task start/end (if using MemoryTracker)
- [ ] git commit hash and timestamp recorded in experiment metadata
- [ ] At least 3 seeds for statistical testing (5+ preferred)

## References

- **Continual Learning Metrics**: van de Ven & Tolias (2019), "Three scenarios for continual learning" ICLR
- **Paired t-Tests**: Larson et al. (2024), "On the utility of learning about humans for human-AI team performance"
- **Multiple-Comparison Correction**: Benjamini & Hochberg (1995), "Controlling the false discovery rate under dependency"
