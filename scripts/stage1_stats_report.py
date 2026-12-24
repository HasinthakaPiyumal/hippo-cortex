#!/usr/bin/env python3
"""
Multi-seed statistical evaluation and reporting for Stage 1 continual learning experiments.

Reads per-method result matrices from JSON/CSV files, computes per-seed metrics (AA, AIA, FM,
BWT, TIL, New-task accuracy), aggregates across seeds with mean ± std, performs paired t-tests
with multiple-comparison correction, and exports markdown, LaTeX, CSV, and JSON reports.

Usage:
    # Offline demo with synthetic data:
    python scripts/stage1_stats_report.py --demo

    # From W&B-exported JSON files:
    python scripts/stage1_stats_report.py \
        --input results/mamba_cl_seed*.json results/inf_ssm_seed*.json \
        --out-dir reports/ --format all

    # With custom significance level:
    python scripts/stage1_stats_report.py --input results/*.csv --alpha 0.01 --format md

OWNER: Thagya Kavindi
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# Optional scipy import with fallback for statistical tests
try:
    from scipy import stats as scipy_stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


@dataclass(frozen=True)
class MemorySnapshot:
    """Memory usage at a point in time."""
    peak_gpu_mb: float = 0.0
    peak_cpu_rss_mb: float = 0.0
    swr_buffer_mb: float = 0.0

    @property
    def total_mb(self) -> float:
        return self.peak_gpu_mb + self.peak_cpu_rss_mb


class ResultMatrix:
    """R[i][j] = accuracy on task j after training through task i (j <= i)."""

    def __init__(self, num_tasks: int) -> None:
        if num_tasks < 1:
            raise ValueError(f"num_tasks must be >= 1, got {num_tasks}")
        self.num_tasks = num_tasks
        self._data: List[List[float]] = [
            [float("nan")] * num_tasks for _ in range(num_tasks)
        ]

    def update(self, task_i: int, task_j: int, accuracy: float) -> None:
        if not (0 <= task_i < self.num_tasks):
            raise IndexError(f"task_i={task_i} out of range [0, {self.num_tasks-1}]")
        if not (0 <= task_j <= task_i):
            raise IndexError(f"task_j={task_j} must satisfy 0 <= task_j <= task_i={task_i}")
        # Detect and convert percentages to fractions
        if accuracy > 1.0:
            if accuracy <= 100.0:
                warnings.warn(
                    f"accuracy={accuracy:.2f} appears to be a percentage. Converting to fraction.",
                    UserWarning, stacklevel=2
                )
                accuracy = accuracy / 100.0
            else:
                raise ValueError(f"accuracy={accuracy} out of valid range")
        self._data[task_i][task_j] = float(accuracy)

    def get(self, task_i: int, task_j: int) -> float:
        value = self._data[task_i][task_j]
        if value != value:  # NaN check
            raise ValueError(f"Entry [{task_i}][{task_j}] has not been set yet.")
        return value

    def as_list(self) -> List[List[float]]:
        return [row[:] for row in self._data]

    def validate(self) -> Tuple[bool, List[str]]:
        """Check lower-triangular structure and report issues."""
        errors = []
        for i in range(self.num_tasks):
            for j in range(self.num_tasks):
                val = self._data[i][j]
                if j > i:
                    if val == val:  # not NaN
                        errors.append(f"Upper triangle set: [{i}][{j}]={val:.4f}")
                else:
                    if val != val:  # NaN in lower triangle
                        errors.append(f"Lower triangle NaN: [{i}][{j}]")
                    elif not (0.0 <= val <= 1.0):
                        errors.append(f"Out of [0,1]: [{i}][{j}]={val:.4f}")
        return len(errors) == 0, errors

    def __repr__(self) -> str:
        rows = []
        for i, row in enumerate(self._data):
            formatted = [f"{v:.4f}" if v == v else "  nan " for v in row]
            rows.append(f"  [{', '.join(formatted)}]")
        return "ResultMatrix(\n" + "\n".join(rows) + "\n)"


def compute_aa(R: ResultMatrix, k: int) -> float:
    """Average Accuracy after finishing task k: AA_k = (1/(k+1)) * sum(a[k][j] for j in 0..k)"""
    if k >= R.num_tasks:
        raise IndexError(f"k={k} exceeds num_tasks-1={R.num_tasks-1}")
    total = sum(R.get(k, j) for j in range(k + 1))
    return total / (k + 1)


def compute_aia(R: ResultMatrix, k: int) -> float:
    """Average Incremental Accuracy: AIA_k = (1/(k+1)) * sum(AA_i for i in 0..k)"""
    if k >= R.num_tasks:
        raise IndexError(f"k={k} exceeds num_tasks-1={R.num_tasks-1}")
    aa_sum = sum(compute_aa(R, i) for i in range(k + 1))
    return aa_sum / (k + 1)


def compute_fm(R: ResultMatrix, k: int) -> float:
    """Forgetting Measure: FM_k = (1/k) * sum(max_peak - final for old tasks).
    Returns 0.0 for k=0 (no old tasks)."""
    if k >= R.num_tasks:
        raise IndexError(f"k={k} exceeds num_tasks-1={R.num_tasks-1}")
    if k == 0:
        return 0.0
    total = 0.0
    for j in range(k):
        peak = max(R.get(i, j) for i in range(j, k))
        final = R.get(k, j)
        total += peak - final
    return total / k


def compute_bwt(R: ResultMatrix, k: int) -> Optional[float]:
    """Backward Transfer: BWT_k = (1/k) * sum(a[k][j] - a[j][j] for j in 0..k-1).
    None if k < 1."""
    if k < 1:
        return None
    total = 0.0
    for j in range(k):
        total += R.get(k, j) - R.get(j, j)
    return total / k


def compute_til(R: ResultMatrix, k: int) -> float:
    """Task-aware Incremental Learning (average accuracy on seen tasks including new).
    TIL_k = AA_k"""
    return compute_aa(R, k)


def compute_new_task_accuracy(R: ResultMatrix, k: int) -> float:
    """Accuracy on the newest task: New_k = a[k][k]"""
    return R.get(k, k)


@dataclass
class SeedMetrics:
    """Per-seed metrics for one method."""
    seed: int
    num_tasks: int
    aa: List[float] = field(default_factory=list)
    aia: List[float] = field(default_factory=list)
    fm: List[float] = field(default_factory=list)
    bwt: List[Optional[float]] = field(default_factory=list)
    til: List[float] = field(default_factory=list)
    new_task_acc: List[float] = field(default_factory=list)
    memory: Optional[MemorySnapshot] = None

    @classmethod
    def from_result_matrix(
        cls, R: ResultMatrix, seed: int, memory: Optional[MemorySnapshot] = None
    ) -> SeedMetrics:
        """Compute all metrics from a ResultMatrix."""
        num_tasks = R.num_tasks
        aa = [compute_aa(R, k) for k in range(num_tasks)]
        aia = [compute_aia(R, k) for k in range(num_tasks)]
        fm = [compute_fm(R, k) for k in range(num_tasks)]
        bwt = [compute_bwt(R, k) for k in range(num_tasks)]
        til = [compute_til(R, k) for k in range(num_tasks)]
        new_task = [compute_new_task_accuracy(R, k) for k in range(num_tasks)]
        return cls(
            seed=seed, num_tasks=num_tasks,
            aa=aa, aia=aia, fm=fm, bwt=bwt, til=til, new_task_acc=new_task,
            memory=memory
        )


@dataclass
class AggregatedMetrics:
    """Multi-seed aggregation with mean and std."""
    method: str
    seeds: List[int]
    num_tasks: int
    aa_mean: List[float] = field(default_factory=list)
    aa_std: List[float] = field(default_factory=list)
    aia_mean: List[float] = field(default_factory=list)
    aia_std: List[float] = field(default_factory=list)
    fm_mean: List[float] = field(default_factory=list)
    fm_std: List[float] = field(default_factory=list)
    bwt_mean: List[Optional[float]] = field(default_factory=list)
    bwt_std: List[Optional[float]] = field(default_factory=list)
    til_mean: List[float] = field(default_factory=list)
    til_std: List[float] = field(default_factory=list)
    new_task_mean: List[float] = field(default_factory=list)
    new_task_std: List[float] = field(default_factory=list)
    efficiency: Optional[Dict[str, float]] = None


def load_result_matrix_from_json(path: Path) -> Tuple[ResultMatrix, Optional[MemorySnapshot]]:
    """Load result matrix from JSON. Format: 2D array (lower-triangular, NaN in upper)."""
    with open(path) as f:
        data = json.load(f)

    # Extract matrix and optional memory
    if isinstance(data, dict):
        matrix_data = data.get("matrix", data.get("result_matrix"))
        memory_data = data.get("memory")
    else:
        matrix_data = data
        memory_data = None

    num_tasks = len(matrix_data)
    R = ResultMatrix(num_tasks)
    for i, row in enumerate(matrix_data):
        for j, val in enumerate(row):
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                R.update(i, j, float(val))

    memory = None
    if memory_data:
        memory = MemorySnapshot(
            peak_gpu_mb=float(memory_data.get("peak_gpu_mb", 0)),
            peak_cpu_rss_mb=float(memory_data.get("peak_cpu_rss_mb", 0)),
            swr_buffer_mb=float(memory_data.get("swr_buffer_mb", 0))
        )

    return R, memory


def load_result_matrix_from_csv(path: Path) -> Tuple[ResultMatrix, Optional[MemorySnapshot]]:
    """Load result matrix from CSV. Format: comma-separated rows with 'nan' for upper triangle."""
    rows = []
    with open(path) as f:
        reader = csv.reader(f)
        for row in reader:
            parsed_row = []
            for val_str in row:
                val_str = val_str.strip()
                if val_str.lower() == "nan":
                    parsed_row.append(float("nan"))
                else:
                    parsed_row.append(float(val_str))
            rows.append(parsed_row)

    num_tasks = len(rows)
    R = ResultMatrix(num_tasks)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            if val == val:  # not NaN
                R.update(i, j, val)

    return R, None


def load_result_matrix(path: Path) -> Tuple[ResultMatrix, Optional[MemorySnapshot]]:
    """Auto-detect format and load."""
    path = Path(path)
    if path.suffix == ".json":
        return load_result_matrix_from_json(path)
    elif path.suffix == ".csv":
        return load_result_matrix_from_csv(path)
    else:
        raise ValueError(f"Unknown format: {path.suffix}")


def aggregate_metrics(
    all_seed_metrics: List[SeedMetrics], method: str
) -> AggregatedMetrics:
    """Aggregate per-seed metrics across all seeds."""
    num_tasks = all_seed_metrics[0].num_tasks
    n_seeds = len(all_seed_metrics)
    seeds = [sm.seed for sm in all_seed_metrics]

    def stats_1d(metric_lists: List[List[float]]) -> Tuple[List[float], List[float]]:
        """Compute mean and sample std across seeds for a 1D metric.
        A metric that no seed has gives empty lists."""
        if not any(metric_lists):
            return [], []
        means, stds = [], []
        for task_idx in range(num_tasks):
            values = [m[task_idx] for m in metric_lists]
            mean_val = np.mean(values)
            if n_seeds > 1:
                std_val = np.std(values, ddof=1)
            else:
                std_val = 0.0
            means.append(float(mean_val))
            stds.append(float(std_val))
        return means, stds

    def stats_bwt(bwt_lists: List[List[Optional[float]]]) -> Tuple[List[Optional[float]], List[Optional[float]]]:
        """Handle BWT with None values. Empty lists if no seed has BWT."""
        if not any(bwt_lists):
            return [], []
        means, stds = [], []
        for task_idx in range(num_tasks):
            values = [m[task_idx] for m in bwt_lists if m[task_idx] is not None]
            if not values:
                means.append(None)
                stds.append(None)
            else:
                mean_val = np.mean(values)
                if len(values) > 1:
                    std_val = np.std(values, ddof=1)
                else:
                    std_val = 0.0
                means.append(float(mean_val))
                stds.append(float(std_val))
        return means, stds

    aa_mean, aa_std = stats_1d([sm.aa for sm in all_seed_metrics])
    aia_mean, aia_std = stats_1d([sm.aia for sm in all_seed_metrics])
    fm_mean, fm_std = stats_1d([sm.fm for sm in all_seed_metrics])
    bwt_mean, bwt_std = stats_bwt([sm.bwt for sm in all_seed_metrics])
    til_mean, til_std = stats_1d([sm.til for sm in all_seed_metrics])
    new_mean, new_std = stats_1d([sm.new_task_acc for sm in all_seed_metrics])

    # Compute efficiency (accuracy gain per MB) if memory is available
    efficiency = None
    if all(sm.memory is not None for sm in all_seed_metrics):
        final_aa = aa_mean[-1] if aa_mean else 0.0
        avg_memory_mb = np.mean([sm.memory.total_mb for sm in all_seed_metrics])
        if avg_memory_mb > 0:
            efficiency = {
                "final_aa": float(final_aa),
                "avg_memory_mb": float(avg_memory_mb),
                "aa_per_mb": float(final_aa / avg_memory_mb) if avg_memory_mb > 0 else 0.0
            }

    return AggregatedMetrics(
        method=method, seeds=seeds, num_tasks=num_tasks,
        aa_mean=aa_mean, aa_std=aa_std,
        aia_mean=aia_mean, aia_std=aia_std,
        fm_mean=fm_mean, fm_std=fm_std,
        bwt_mean=bwt_mean, bwt_std=bwt_std,
        til_mean=til_mean, til_std=til_std,
        new_task_mean=new_mean, new_task_std=new_std,
        efficiency=efficiency
    )


def cohens_d_z(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d_z for paired samples: d_z = mean(x - y) / std(x - y)."""
    diff = x - y
    mean_diff = np.mean(diff)
    std_diff = np.std(diff, ddof=1)
    if std_diff < 1e-10:
        return 0.0
    return float(mean_diff / std_diff)


def paired_t_test(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Paired t-test comparing two methods across seeds.
    Returns: t-statistic, p-value, Cohen's d_z."""
    if np.max(np.abs(x - y)) < 1e-12:
        return 0.0, 1.0, 0.0  # identical results: t is 0/0, so report "no difference"
    if HAS_SCIPY:
        t_stat, p_val = scipy_stats.ttest_rel(x, y)
        d_z = cohens_d_z(x, y)
        return float(t_stat), float(p_val), d_z
    else:
        # Fallback: compute t-statistic manually
        diff = x - y
        n = len(diff)
        mean_diff = np.mean(diff)
        se_diff = np.std(diff, ddof=1) / np.sqrt(n)
        if se_diff < 1e-10:
            t_stat = 0.0
        else:
            t_stat = mean_diff / se_diff
        # Approximate p-value using t-distribution
        df = n - 1
        # Simple approximation: skip exact p-value computation
        p_val = 2.0 * (1.0 - normal_cdf(abs(t_stat)))
        d_z = cohens_d_z(x, y)
        return float(t_stat), float(p_val), d_z


def normal_cdf(x: float) -> float:
    """Simple approximation of CDF for standard normal (for fallback stat test)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni correction for multiple comparisons."""
    n = len(p_values)
    indexed = [(p, i) for i, p in enumerate(p_values)]
    indexed.sort()
    corrected = [0.0] * n
    for rank, (p, i) in enumerate(indexed):
        corrected[i] = min(1.0, p * (n - rank))
    return corrected


def benjamini_hochberg(p_values: List[float], fdr: float = 0.05) -> List[bool]:
    """Benjamini-Hochberg FDR control. Returns True for rejected hypotheses."""
    n = len(p_values)
    indexed = [(p, i) for i, p in enumerate(p_values)]
    indexed.sort(reverse=True)
    threshold = None
    rejected = [False] * n
    for rank, (p, i) in enumerate(indexed):
        critical_val = fdr * (n - rank) / n
        if p <= critical_val:
            threshold = critical_val
            break
    if threshold is not None:
        for p, i in indexed:
            if p <= threshold:
                rejected[i] = True
    return rejected


def ci_paired_t(diff: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
    """95% confidence interval for paired differences.
    One seed says nothing about the spread, so the interval is unbounded."""
    n = len(diff)
    if n < 2:
        return float("-inf"), float("inf")
    mean_diff = np.mean(diff)
    se_diff = np.std(diff, ddof=1) / np.sqrt(n)
    # t-critical value (two-tailed)
    df = n - 1
    alpha = 1.0 - confidence
    if HAS_SCIPY:
        t_crit = scipy_stats.t.ppf(1.0 - alpha / 2.0, df)
    else:
        # Rough approximation for t-critical
        t_crit = 1.96
    margin = t_crit * se_diff
    return float(mean_diff - margin), float(mean_diff + margin)


def export_markdown(
    all_agg: Dict[str, AggregatedMetrics],
    alpha: float,
    out_path: Path,
    pairwise_stats: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    """Export markdown report with tables and statistical tests."""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Stage 1 Continual Learning Evaluation Report\n\n")

        # Summary table
        f.write("## Final Metrics Summary\n\n")
        f.write("| Method | Seed(s) | Final AA | Final AIA | Final FM |\n")
        f.write("|--------|---------|----------|-----------|----------|\n")
        for method, agg in all_agg.items():
            final_aa = agg.aa_mean[-1] if agg.aa_mean else 0.0
            final_aia = agg.aia_mean[-1] if agg.aia_mean else 0.0
            final_fm = agg.fm_mean[-1] if agg.fm_mean else 0.0
            seeds_str = ",".join(map(str, agg.seeds))
            f.write(
                f"| {method} | {seeds_str} | {final_aa:.4f} ± {agg.aa_std[-1]:.4f} | "
                f"{final_aia:.4f} ± {agg.aia_std[-1]:.4f} | "
                f"{final_fm:.4f} ± {agg.fm_std[-1]:.4f} |\n"
            )

        # Per-task metrics
        f.write("\n## Per-Task Metrics (AA)\n\n")
        f.write("| Task | ")
        for method in all_agg.keys():
            f.write(f"{method} | ")
        f.write("\n")
        f.write("|------|")
        for _ in all_agg.keys():
            f.write("---------|")
        f.write("\n")
        for task_idx in range(all_agg[next(iter(all_agg))].num_tasks):
            f.write(f"| {task_idx} | ")
            for agg in all_agg.values():
                mean = agg.aa_mean[task_idx]
                std = agg.aa_std[task_idx]
                f.write(f"{mean:.4f} ± {std:.4f} | ")
            f.write("\n")

        # Efficiency table
        f.write("\n## Memory Efficiency (if available)\n\n")
        f.write("| Method | Final AA | Avg Memory (MB) | AA/MB |\n")
        f.write("|--------|----------|-----------------|-------|\n")
        for method, agg in all_agg.items():
            if agg.efficiency:
                e = agg.efficiency
                f.write(
                    f"| {method} | {e['final_aa']:.4f} | {e['avg_memory_mb']:.1f} | "
                    f"{e['aa_per_mb']:.6f} |\n"
                )

        # Statistical tests
        if pairwise_stats and len(all_agg) >= 2:
            f.write(f"\n## Paired t-Tests (alpha={alpha:.3f})\n\n")
            f.write("Comparing AA and FM across seeds (Holm-Bonferroni corrected).\n\n")
            for pair_key, stats in pairwise_stats.items():
                f.write(f"### {pair_key}\n\n")
                f.write("| Metric | t-stat | p-value | p-adj | d_z | 95% CI |\n")
                f.write("|--------|--------|---------|-------|-----|--------|\n")
                for metric_name, stat in stats.items():
                    p_adj = stat.get("p_adj", stat.get("p_val", 0.0))
                    ci = stat.get("ci", (0, 0))
                    f.write(
                        f"| {metric_name} | {stat['t']:.3f} | {stat['p_val']:.4f} | "
                        f"{p_adj:.4f} | {stat['d_z']:.3f} | "
                        f"[{ci[0]:.4f}, {ci[1]:.4f}] |\n"
                    )

        f.write("\n---\n")
        f.write("*Report generated by scripts/stage1_stats_report.py*\n")


def export_csv(all_agg: Dict[str, AggregatedMetrics], out_path: Path) -> None:
    """Export CSV with one row per method and task."""
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method", "seed", "task", "aa", "aia", "fm", "bwt", "til", "new_task_acc"
        ])
        for method, agg in all_agg.items():
            seeds_str = ",".join(map(str, agg.seeds))
            for task_idx in range(agg.num_tasks):
                aa = agg.aa_mean[task_idx]
                aia = agg.aia_mean[task_idx]
                fm = agg.fm_mean[task_idx]
                bwt = agg.bwt_mean[task_idx] if agg.bwt_mean[task_idx] is not None else ""
                til = agg.til_mean[task_idx]
                new = agg.new_task_mean[task_idx]
                writer.writerow([method, seeds_str, task_idx, aa, aia, fm, bwt, til, new])


def export_json(all_agg: Dict[str, AggregatedMetrics], out_path: Path) -> None:
    """Export JSON with full metrics."""
    output = {}
    for method, agg in all_agg.items():
        output[method] = {
            "seeds": agg.seeds,
            "num_tasks": agg.num_tasks,
            "aa": {"mean": agg.aa_mean, "std": agg.aa_std},
            "aia": {"mean": agg.aia_mean, "std": agg.aia_std},
            "fm": {"mean": agg.fm_mean, "std": agg.fm_std},
            "bwt": {"mean": agg.bwt_mean, "std": agg.bwt_std},
            "til": {"mean": agg.til_mean, "std": agg.til_std},
            "new_task_acc": {"mean": agg.new_task_mean, "std": agg.new_task_std},
            "efficiency": agg.efficiency,
        }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)


def export_latex(
    all_agg: Dict[str, AggregatedMetrics],
    alpha: float,
    out_path: Path,
    pairwise_stats: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    """Export LaTeX booktabs table."""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("% Stage 1 Continual Learning Evaluation (LaTeX booktabs format)\n")
        f.write("\\begin{table}\n")
        f.write("\\centering\n")
        f.write("\\caption{Final Metrics by Method}\n")
        f.write("\\label{tab:stage1-metrics}\n")

        num_methods = len(all_agg)
        col_spec = "l" + "r" * (num_methods * 3)
        f.write(f"\\begin{{tabular}}{{{col_spec}}}\n")
        f.write("\\toprule\n")

        # Header
        methods = list(all_agg.keys())
        f.write("Metric")
        for method in methods:
            f.write(f" & \\textbf{{{method}}}")
        f.write(" \\\\\n")
        f.write("\\midrule\n")

        # Final AA
        f.write("Final AA")
        for method in methods:
            agg = all_agg[method]
            final = agg.aa_mean[-1]
            std = agg.aa_std[-1]
            f.write(f" & ${final:.4f} \\pm {std:.4f}$")
        f.write(" \\\\\n")

        # Final AIA
        f.write("Final AIA")
        for method in methods:
            agg = all_agg[method]
            final = agg.aia_mean[-1]
            std = agg.aia_std[-1]
            f.write(f" & ${final:.4f} \\pm {std:.4f}$")
        f.write(" \\\\\n")

        # Final FM
        f.write("Final FM")
        for method in methods:
            agg = all_agg[method]
            final = agg.fm_mean[-1]
            std = agg.fm_std[-1]
            f.write(f" & ${final:.4f} \\pm {std:.4f}$")
        f.write(" \\\\\n")

        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")


def demo_matrices() -> Dict[str, List[Tuple[ResultMatrix, int]]]:
    """Generate synthetic 3-seed demo matrices with known expected values."""
    methods = {}

    # Method A: strong on old tasks
    for seed in [0, 10, 100]:
        R = ResultMatrix(num_tasks=5)
        base = 0.80 + seed * 0.001
        for i in range(5):
            for j in range(i + 1):
                R.update(i, j, base + (i - j) * 0.02 + np.random.RandomState(seed * 100 + i * 10 + j).normal(0, 0.01))
        if "Method_A" not in methods:
            methods["Method_A"] = []
        methods["Method_A"].append((R, seed))

    # Method B: weaker but more stable
    for seed in [0, 10, 100]:
        R = ResultMatrix(num_tasks=5)
        base = 0.75 + seed * 0.001
        for i in range(5):
            for j in range(i + 1):
                R.update(i, j, base + (i - j) * 0.005 + np.random.RandomState(seed * 100 + i * 10 + j + 50).normal(0, 0.005))
        if "Method_B" not in methods:
            methods["Method_B"] = []
        methods["Method_B"].append((R, seed))

    return methods


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-seed statistical evaluation for Stage 1 continual learning."
    )
    parser.add_argument("--input", nargs="*", help="Input JSON/CSV files (glob patterns supported)")
    parser.add_argument("--out-dir", default=".", help="Output directory")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level")
    parser.add_argument(
        "--format", default="md", choices=["md", "latex", "csv", "json", "all"],
        help="Output format(s)"
    )
    parser.add_argument("--demo", action="store_true", help="Run offline demo with synthetic data")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    if args.demo:
        print("Running demo with synthetic 3-seed matrices...")
        demo_data = demo_matrices()
        all_seed_data: Dict[str, List[Tuple[ResultMatrix, int]]] = demo_data
    else:
        if not args.input:
            parser.error("--input required unless --demo is specified")
        all_seed_data = defaultdict(list)

        # Group files by method name
        for file_pattern in args.input:
            from glob import glob
            for file_path in glob(file_pattern):
                path = Path(file_path)
                try:
                    R, mem = load_result_matrix(path)
                    # Extract method from filename (e.g., mamba_cl_seed0.json -> mamba_cl)
                    method = path.stem.rsplit("_seed", 1)[0] if "_seed" in path.stem else path.stem
                    # Extract seed number
                    seed_part = path.stem.rsplit("_seed", 1)[1] if "_seed" in path.stem else "0"
                    try:
                        seed = int(seed_part)
                    except ValueError:
                        seed = 0
                    all_seed_data[method].append((R, seed))
                    print(f"Loaded {method} seed {seed} from {path}")
                except Exception as e:
                    print(f"Warning: failed to load {path}: {e}", file=sys.stderr)

    # Compute metrics per seed
    all_metrics: Dict[str, List[SeedMetrics]] = {}
    for method, seed_matrices in all_seed_data.items():
        all_metrics[method] = []
        for R, seed in seed_matrices:
            valid, errors = R.validate()
            if not valid:
                print(f"Warning: validation failed for {method} seed {seed}: {errors}", file=sys.stderr)
            sm = SeedMetrics.from_result_matrix(R, seed)
            all_metrics[method].append(sm)
        all_metrics[method].sort(key=lambda sm: sm.seed)

    # Aggregate across seeds
    all_agg: Dict[str, AggregatedMetrics] = {}
    for method, seed_metrics in all_metrics.items():
        if not seed_metrics:
            continue
        agg = aggregate_metrics(seed_metrics, method)
        all_agg[method] = agg
        print(f"{method}: {len(seed_metrics)} seeds, {agg.num_tasks} tasks")
        print(f"  Final AA: {agg.aa_mean[-1]:.4f} ± {agg.aa_std[-1]:.4f}")

    # Pairwise statistical tests
    pairwise_stats = {}
    if len(all_agg) >= 2:
        methods_list = sorted(all_agg.keys())
        for i, m1 in enumerate(methods_list):
            for m2 in methods_list[i + 1:]:
                agg1, agg2 = all_agg[m1], all_agg[m2]
                pair_key = f"{m1} vs {m2}"

                # Collect AA values
                aa1_final = np.array([sm.aa[-1] for sm in all_metrics[m1]])
                aa2_final = np.array([sm.aa[-1] for sm in all_metrics[m2]])

                # Paired t-test requires same number of seeds
                if len(aa1_final) == len(aa2_final):
                    t_aa, p_aa, d_z_aa = paired_t_test(aa1_final, aa2_final)
                    ci_aa = ci_paired_t(aa1_final - aa2_final)

                    fm1_final = np.array([sm.fm[-1] for sm in all_metrics[m1]])
                    fm2_final = np.array([sm.fm[-1] for sm in all_metrics[m2]])
                    t_fm, p_fm, d_z_fm = paired_t_test(fm1_final, fm2_final)
                    ci_fm = ci_paired_t(fm1_final - fm2_final)

                    pairwise_stats[pair_key] = {
                        "AA": {"t": t_aa, "p_val": p_aa, "d_z": d_z_aa, "ci": ci_aa},
                        "FM": {"t": t_fm, "p_val": p_fm, "d_z": d_z_fm, "ci": ci_fm},
                    }
                    # Holm-Bonferroni correction
                    p_vals = [p_aa, p_fm]
                    p_adj = holm_bonferroni(p_vals)
                    pairwise_stats[pair_key]["AA"]["p_adj"] = p_adj[0]
                    pairwise_stats[pair_key]["FM"]["p_adj"] = p_adj[1]

    # Export
    formats = ["md", "latex", "csv", "json"] if args.format == "all" else [args.format]
    for fmt in formats:
        if fmt == "md":
            out_path = out_dir / "stats_report.md"
            export_markdown(all_agg, args.alpha, out_path, pairwise_stats)
            print(f"Wrote {out_path}")
        elif fmt == "latex":
            out_path = out_dir / "stats_report.tex"
            export_latex(all_agg, args.alpha, out_path, pairwise_stats)
            print(f"Wrote {out_path}")
        elif fmt == "csv":
            out_path = out_dir / "stats_report.csv"
            export_csv(all_agg, out_path)
            print(f"Wrote {out_path}")
        elif fmt == "json":
            out_path = out_dir / "stats_report.json"
            export_json(all_agg, out_path)
            print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
