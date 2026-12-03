# Stage 1 Evaluation & Tracking Protocol

Concise reference for evaluating and comparing continual-learning methods on Stage 1 (Split-CIFAR100). Ground truth implementations live in:

- `hippocortex/utils/metrics.py` (`ResultMatrix`, `compute_aa`, `compute_aia`, `compute_fm`, `ContinualMetrics`)
- `hippocortex/utils/memory_tracker.py` (`MemoryTracker`, `SWRBufferProtocol`)
- `hippocortex/utils/wandb_logger.py` (`init`, `log`, `finish`)
- `experiments/stage1_split_cifar100/eval_baseline.py` (`fetch_wandb_run`, `compute_bwt`, `write_main_table`)
- `scripts/stage1_stats_report.py` (offline multi-seed statistical reporting CLI)

---

## 1. `ResultMatrix` Convention & Scaling Rules

The lower-triangular result matrix `R` of shape `(T, T)` (0-indexed tasks `0 .. T-1`) stores:

$$R[i, j] = \text{accuracy on task } j\text{'s test set after finishing training on task } i, \quad 0 \le j \le i < T.$$

- **Lower triangle only:** Entries with `j > i` are strictly undefined (`NaN` in `ResultMatrix`, rejected as invalid by `ResultMatrix.update` and flagged by `scripts/stage1_stats_report.py`).
- **Missing / unset entries:** `ResultMatrix.get(i, j)` raises `ValueError` on `NaN`. Do not substitute `0.0` for missing evaluations; `0.0` means 0% accuracy.
- **Note on `run_finetune.py`:** `experiments/stage1_split_cifar100/run_finetune.py` initializes its serialized JSON matrix `R` to `0.0` in the upper triangle for JSON compatibility while feeding fractions in `[0, 1]` to `ContinualMetrics`. Only the lower triangle (`j <= i`) is valid.

### Fraction vs. Percentage Scaling

| Layer | Unit | Range | Notes |
| --- | --- | --- | --- |
| `ResultMatrix` & `ContinualMetrics` | Fraction | `[0.0, 1.0]` | Emits `UserWarning` if value is outside `[0, 1]` |
| `eval_baseline.py` (`fetch_wandb_run`, `compute_bwt`, CSV/MD tables) | Percentage / pp | `[0.0, 100.0]` | Converts W&B values with `v <= 1.0` via `v * 100.0` |
| `run_finetune.py` JSON output (`R`, `AA`, `AIA`, `FM`) | Percentage | `[0.0, 100.0]` | Divides by `100.0` when calling `cl_metrics.record(...)` |
| `scripts/stage1_stats_report.py` | Internal fraction, display `%` / `pp` | `[0.0, 1.0]` internal | Auto-detects percentage matrices (`max > 1.0`) with warning |

> Never mix fractions and percentages inside the same matrix. In `eval_baseline.py`, scaling happens per scalar key; in `stage1_stats_report.py`, scale detection checks the entire lower triangle at once and warns when values span both `<= 1.0` (median) and `> 10.0` (max).

---

## 2. Exact Metric Formulas & Edge Cases

Let `k` be the 0-indexed task just completed (`k = T - 1` for final Stage 1 metrics). All formulas below use fraction units in `[0, 1]`; multiply by `100` for percentages (`%`) or percentage points (`pp`).

| Metric | Formula | Source | Edge Cases |
| --- | --- | --- | --- |
| **AA** (Average Accuracy) | $\mathrm{AA}_k = \frac{1}{k+1} \sum_{j=0}^{k} R[k, j]$ | `compute_aa(R, k)` | For `k = 0`, $\mathrm{AA}_0 = R[0, 0]$. Bounded in `[0, 1]`. |
| **AIA** (Average Incremental Accuracy) | $\mathrm{AIA}_k = \frac{1}{k+1} \sum_{i=0}^{k} \mathrm{AA}_i$ | `compute_aia(R, k)` | For `k = 0`, $\mathrm{AIA}_0 = \mathrm{AA}_0$. Rewards early stability even if final accuracy drops. |
| **FM** (Forgetting Measure) | $\mathrm{FM}_k = \frac{1}{k} \sum_{j=0}^{k-1} \left(\max_{i \in \{j, \dots, k-1\}} R[i, j] - R[k, j]\right)$ | `compute_fm(R, k)` | Returns `0.0` for `k = 0`. Positive = forgetting; negative = retroactive gain. Excludes newest task `k`. |
| **BWT** (Backward Transfer) | $\mathrm{BWT}_k = \frac{1}{k} \sum_{j=0}^{k-1} \left(R[k, j] - R[j, j]\right)$ | `eval_baseline.compute_bwt` | Returns `None` if fewer than 2 tasks have matrix rows. Negative = forgetting; positive = improvement. |
| **TIL** (Task-IL Accuracy) | Mean of per-task accuracy using only task `j`'s own logits / head | W&B `TIL_AA` or run metadata | Cannot be derived from a Class-IL `ResultMatrix`; reported as `None`/`N/A` if not logged. |
| **New** (New-task Accuracy) | $\mathrm{New}_k = R[k, k]$ | `stage1_stats_report.py` | Accuracy on the most recently trained task right after training it (plasticity probe). |
| **Old** (Old-task Accuracy) | $\mathrm{Old}_k = \frac{1}{k} \sum_{j=0}^{k-1} R[k, j]$ | `stage1_stats_report.py` | Returns `None` for `k = 0`. Directly pairs with `New` to expose recency bias. |

### `FM` vs. `-BWT`

`FM` measures loss relative to each task's **historical peak** across `i in [j, k-1]`, whereas `-BWT` measures loss strictly relative to the **diagonal** `R[j, j]`:

- If accuracy on every old task declines monotonically after task `j`, then $\mathrm{FM}_k = -\mathrm{BWT}_k$.
- If replay or sleep temporarily boosts task `j` after task `j+1` before a later drop, then $\mathrm{FM}_k > -\mathrm{BWT}_k$.

---

## 3. Worked Example: Why `FM` Excludes the Newest Task

Consider a 3-task (`T = 3`, `k = 2`) comparison between a naive **Plastic** head and a **Balanced** model (fractions shown, percentages in parentheses):

**Model A — Plastic (severe recency bias):**

| After task `i` | `j = 0` | `j = 1` | `j = 2` |
| --- | ---: | ---: | ---: |
| `i = 0` | 0.90 | — | — |
| `i = 1` | 0.30 | 0.92 | — |
| `i = 2` | 0.20 | 0.32 | 0.94 |

- $\mathrm{AA}_2 = (0.20 + 0.32 + 0.94) / 3 = 0.4867$ (`48.67%`)
- $\mathrm{FM}_2 = \frac{(0.90 - 0.20) + (0.92 - 0.32)}{2} = \frac{0.70 + 0.60}{2} = 0.6500$ (`65.00%`)
- $\mathrm{Old}_2 = (0.20 + 0.32) / 2 = 0.2600$ (`26.00%`), $\mathrm{New}_2 = 0.9400$ (`94.00%`), gap $\mathrm{New} - \mathrm{Old} = +68.00\text{ pp}$

**Model B — Balanced (over-regularized if frozen, low plasticity):**

| After task `i` | `j = 0` | `j = 1` | `j = 2` |
| --- | ---: | ---: | ---: |
| `i = 0` | 0.90 | — | — |
| `i = 1` | 0.89 | 0.45 | — |
| `i = 2` | 0.88 | 0.44 | 0.14 |

- $\mathrm{AA}_2 = (0.88 + 0.44 + 0.14) / 3 = 0.4867$ (`48.67%`) — **identical `AA` to Model A!**
- $\mathrm{FM}_2 = \frac{(0.90 - 0.88) + (0.45 - 0.44)}{2} = \frac{0.02 + 0.01}{2} = 0.0150$ (`1.50%`)
- $\mathrm{Old}_2 = (0.88 + 0.44) / 2 = 0.6600$ (`66.00%`), $\mathrm{New}_2 = 0.1400$ (`14.00%`), gap $\mathrm{New} - \mathrm{Old} = -52.00\text{ pp}$

**Key takeaway:**

1. `FM` **must exclude** the newest task `j = k` because task `k` has no prior accuracy to forget (`max_{i < k} R[i, k]` is undefined).
2. A nearly frozen model achieves near-zero `FM` (`1.50%`) simply by refusing to learn new tasks (`New = 14.00%`), while a plastic baseline hits high `New` (`94.00%`) at the expense of catastrophic forgetting (`FM = 65.00%`, `Old = 26.00%`).
3. Therefore, every Stage 1 comparison table should report **`Old` (`0..T-2`), `New` (`T-1`), and `AA` alongside `FM`** (automated by `scripts/stage1_stats_report.py`'s Old-vs-New diagnostic and task-by-task delta table).

---

## 4. Class-IL vs. Task-IL Evaluation Rules

| Setting | Head Mode | Argmax Domain | Task ID at Test Time | Primary Use |
| --- | --- | --- | --- | --- |
| **Class-IL (CIL)** | `model.backbone.head_mode: shared` (one 100-way head) | All seen classes `0 .. (t+1) * C - 1` | **No** | Headline Stage 1 benchmark comparison (`eval.mode: class_il`) |
| **Task-IL (TIL)** | `per_task` head or sliced logits of shared head | Only task `j`'s classes `[j*C, (j+1)*C)` | **Yes** | Diagnostic upper bound isolating representation drift from head bias |

- **Never compare a Class-IL run directly against a Task-IL number** in the same column.
- When aggregating across tasks with equal class counts (e.g., `10 × 10` or `20 × 5` on Split-CIFAR100), unweighted mean across tasks equals sample-weighted mean across test images. If task sizes ever differ, report sample-weighted accuracy explicitly.
- When comparing Mamba-CL under its original protocol vs. Inf-SSM's shared-head protocol, include the protocol footnote from `eval_baseline.py` noting parameter count and head mode differences.

---

## 5. Fair Variant-Selection Protocol (Preventing Test-Set Leakage)

Split-CIFAR100 provides a fixed official test set (`100` images per class, `10,000` total). To prevent hyperparameter overfitting and test-set leakage during method/ablation selection:

1. **Carve a 10% held-out validation split from the training set** of each task (stratified per class: `450` train / `50` val images per class in CIFAR-100) using a fixed split seed separate from the model training seed.
2. **Use only the validation split** to pick among sleep variants (e.g., drift-mapped vs. stale sleep vs. plain head), learning rates, `null_eta`, `kl_weight`, `replay_weight`, or rank budgets.
3. **Freeze the selected configuration before evaluating on the official test set.** Report official test-set numbers once for the frozen configuration across all evaluation seeds (e.g., `0, 10, 100`).
4. **Never report a "best-of-sweep" test-set row** without marking it as exploratory and keeping it outside the headline comparison table.

---

## 6. Multi-Seed Statistical Testing Guidelines

Stage 1 uses paired seeds (typically `0, 10, 100`) so every method sees the same task order and data shuffling per seed.

- **Summary statistics:** Report **mean ± sample standard deviation** (`ddof=1`). If only a single seed (`n = 1`) is available (for example, when an upstream authors' task-0 checkpoint exists only for seed `0`), report the point estimate cleanly without `±` or a fake `0.00` standard deviation, and explicitly note the single-seed caveat in the table caption.
- **Two-sided paired t-test:** Compare matched seed pairs `d_s = M_A(s) - M_B(s)` on `AA` and `FM`:
  $$t = \frac{\bar{d}}{s_d / \sqrt{n}}, \quad \text{df} = n - 1.$$
  Use SciPy (`scipy.stats.t`) when installed; `scripts/stage1_stats_report.py` falls back to an exact regularized incomplete beta implementation if SciPy is absent.
- **Low power at `n = 3` (`df = 2`):** The two-sided critical value at `alpha = 0.05` is $t_{0.975, 2} \approx 4.303$ (vs. `2.776` at `n = 5` and `2.262` at `n = 10`). With only 3 seeds, small or moderate real gains routinely yield `p > 0.05`, while tiny paired variance can inflate `|t|` and Cohen's `d_z`. Always inspect the **95% confidence interval** and **absolute gain in percentage points** alongside `p`.
- **Multiple-comparison corrections:** When testing `m` method pairs on the same metric family, adjust raw p-values using both:
  - **Holm-Bonferroni** (step-down, controls family-wise error rate / FWER — preferred for headline claims).
  - **Benjamini-Hochberg** (step-up, controls false discovery rate / FDR — informative for exploratory ablations).
- **Effect size:** Report paired Cohen's $d_z = \bar{d} / s_d$. When $s_d = 0$, `d_z` is undefined (`N/A` in `stage1_stats_report.py`) and the test is flagged as `zero_variance`.
- **Re-running offline:**

  ```bash
  python scripts/stage1_stats_report.py --demo
  python scripts/stage1_stats_report.py --input path/to/runs.json --out-dir results/stage1_split_cifar100/stats_report --format all
  ```

---

## 7. W&B Logging Schema & Resume Support

HippoCortex Stage 1 runs log to project **`hippocortex-stage1`** (`experiments/stage1_split_cifar100/config.yaml`: `logging.wandb_project`). All wrapper calls in `hippocortex/utils/wandb_logger.py` are safe no-ops when `logging.use_wandb: false` or `wandb` is not installed.

### Metric Key Mapping

| Method / Project | Task Index Key | Headline Keys | Per-Task Matrix Keys | Source |
| --- | --- | --- | --- | --- |
| `mamba_cl` (original protocol) | `task` | `class_inc_last_acc` → `AA`, `class_inc_last_forg` → `FM` | Not logged (`BWT` is `None`) | `eval_baseline.py` `_WANDB_KEY_MAP` |
| `inf_ssm` (and shared-head `mamba_cl`) | `task` | `AA`, `AIA`, `FM`, `TIL_AA` → `TIL` | `test/class_<i>_acc` (fractions) | `eval_baseline.py` `_WANDB_KEY_MAP`, `_CLASS_ACC_RE` |
| `hippocortex` (`hippocortex-stage1`) | `task` | `AA`, `AIA`, `FM` (summary logs `AA`, `AIA`, `FM`, `memory_mb`, `peak_gpu_mb`, `seed`) | `acc/task_<eval_id>` | `experiments/stage1_split_cifar100/run.py` |
| `hippocortex` trainer & memory keys | `task` | `loss_warmup`, `loss_joint`, `loss_consolidation`, `replay_loss`, `replay_elbo`, `proj_params_projected`, `proj_params_skipped` | `memory/gpu_allocated_mb`, `memory/cpu_rss_mb`, `memory/swr_buffer_mb` | `run.py`, `test_wandb_logger.py` |

### Resume Support

1. On first start, `wandb_logger.init(cfg)` calls `wandb.init(..., id=None, resume="allow")` and writes the assigned run ID to `{checkpoint_dir}/wandb_run_id.txt`.
2. On a resumed session, `init(cfg)` reads `{checkpoint_dir}/wandb_run_id.txt` and passes `id=<saved_id>, resume="allow"`, ensuring subsequent tasks append to the same W&B run.
3. When reading a resumed run back, `eval_baseline.fetch_wandb_run(...)` groups rows by `int(row["task"])` and keeps the **last** row per task (deduplicating retried tasks).
4. Set `WANDB_API_KEY` via environment variable (or `WANDB_MODE=disabled` for offline runs). Never commit API keys or `.env` files.

---

## 8. Memory Accounting Guide

Always separate **transient peak training memory** from **persistent continual-learning state**:

| Category | What It Measures | How It Is Measured | Units |
| --- | --- | --- | --- |
| **Peak GPU VRAM** | Activations, optimizer states, gradients, backbone weights during training | `MemoryTracker.peak_gpu_mb` / snapshot `gpu_peak_allocated_mb` (`torch.cuda.max_memory_allocated`) | MiB |
| **Peak CPU RSS** | Host process resident memory (dataloader buffers, tensors, Python runtime) | `MemoryTracker.peak_cpu_rss_mb` (`psutil.Process().memory_info().rss`) | MiB |
| **Persistent replay state** | Retained state needed across future tasks (e.g., `StatsBuffer` `(μ, σ²)` tensors) | `buffer.memory_bytes() / (1024 ** 2)` via `SWRBufferProtocol` | MiB |

- `StatsBuffer.memory_bytes()` satisfies the exact contract `len(task_ids) * d_model * 2 * element_size` (e.g., for `T = 10` tasks, `d_model = 384`, `float32`: `10 × 384 × 2 × 4 = 30,720 bytes ≈ 0.0293 MiB`).
- `MemoryTracker.summary()` reports `constant_footprint_ok`, which checks whether per-task GPU allocation deltas stay within `< 5.0 MB` between `task_start(t)` and `task_end(t)`.
- Note: on CPU-only hosts where CUDA is unavailable, `MemoryTracker` warns once and sets GPU fields to `0.0` while still recording valid `cpu_rss_mb`, `cpu_vms_mb`, and `swr_buffer_mb`.
- In `scripts/stage1_stats_report.py`, **accuracy gain per MB** divides `AA` gain (`pp` over baseline) strictly by the **delta in persistent replay-state footprint (`Δ MB`)**, keeping transient peak VRAM/RSS reported in adjacent columns so memory efficiency claims stay apples-to-apples.

