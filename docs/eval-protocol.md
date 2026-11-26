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
