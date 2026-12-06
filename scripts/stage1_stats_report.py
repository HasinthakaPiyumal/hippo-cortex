#!/usr/bin/env python3
"""
Standalone multi-seed statistical evaluation and reporting CLI for Stage 1
(Split-CIFAR100).

Reuses ``hippocortex.utils.metrics`` read-only and works completely offline
without W&B or a GPU.

Usage:
    python scripts/stage1_stats_report.py --demo
    python scripts/stage1_stats_report.py --input path/to/runs.json --out-dir out/stats
    python scripts/stage1_stats_report.py --input path/to/runs.csv --format md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from scipy import stats as _scipy_stats  # type: ignore
except ImportError:  # pragma: no cover - exercised by fallback tests
    _scipy_stats = None

# Ensure repo root is importable when invoked as `python scripts/stage1_stats_report.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hippocortex.utils.metrics import (  # noqa: E402
    ResultMatrix,
    compute_aa,
    compute_aia,
    compute_fm,
)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeedRun:
    """Validated single-seed evaluation matrix and optional metadata."""

    method: str
    seed: int
    matrix: ResultMatrix
    scale_detected: str  # "fraction" | "percent"
    til: Optional[float] = None  # fraction in [0, 1] if available
    memory_mb: Optional[float] = None  # persistent replay-state footprint (MiB)
    peak_gpu_mb: Optional[float] = None
    peak_cpu_rss_mb: Optional[float] = None
    source: str = ""

    @property
    def num_tasks(self) -> int:
        return self.matrix.num_tasks


@dataclass(frozen=True)
class SeedMetrics:
    """Per-seed Stage 1 metrics derived from a validated ResultMatrix (fractions in [0, 1])."""

    method: str
    seed: int
    num_tasks: int
    aa: float
    aia: float
    fm: float
    bwt: Optional[float]
    til: Optional[float]
    new_acc: float
    old_acc: Optional[float]
    final_row: Tuple[float, ...]
    memory_mb: Optional[float]
    peak_gpu_mb: Optional[float]
    peak_cpu_rss_mb: Optional[float]
    source: str = ""


@dataclass(frozen=True)
class SummaryStat:
    """Sample mean and sample standard deviation across seeds."""

    n: int
    mean: Optional[float]
    std: Optional[float]  # None when n < 2 (graceful single-seed fallback)

    def format_pct(self, decimals: int = 2) -> str:
        if self.mean is None:
            return "N/A"
        mean_pct = self.mean * 100.0
        if self.std is None:
            return f"{mean_pct:.{decimals}f}"
        return f"{mean_pct:.{decimals}f} ± {self.std * 100.0:.{decimals}f}"


@dataclass
class MethodSummary:
    """Aggregated multi-seed metrics for one method."""

    method: str
    seeds: List[int]
    num_tasks: int
    aa: SummaryStat
    aia: SummaryStat
    fm: SummaryStat
    bwt: SummaryStat
    til: SummaryStat
    new_acc: SummaryStat
    old_acc: SummaryStat
    memory_mb: SummaryStat
    peak_gpu_mb: SummaryStat
    peak_cpu_rss_mb: SummaryStat
    per_task_final_mean: List[float] = field(default_factory=list)
    per_task_final_std: List[Optional[float]] = field(default_factory=list)
    seed_metrics: List[SeedMetrics] = field(default_factory=list)


@dataclass(frozen=True)
class PairedTestResult:
    """Result of a two-sided paired t-test comparing ``method_a - method_b``."""

    metric: str
    method_a: str
    method_b: str
    common_seeds: Tuple[int, ...]
    n_pairs: int
    df: Optional[int]
    mean_diff: Optional[float]  # fraction (or pct/100)
    std_diff: Optional[float]
    t_stat: Optional[float]
    p_value: Optional[float]
    p_holm: Optional[float] = None
    p_bh: Optional[float] = None
    cohens_dz: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    alpha: float = 0.05
    significant_raw: Optional[bool] = None
    significant_holm: Optional[bool] = None
    significant_bh: Optional[bool] = None
    backend: str = "scipy"
    status: str = "ok"  # "ok" | "zero_variance" | "insufficient_seeds"


# ---------------------------------------------------------------------------
# Validation & ResultMatrix construction
# ---------------------------------------------------------------------------


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"", "nan", "none", "null", "na", "n/a"}
    if isinstance(value, (int, float)):
        return math.isnan(float(value))
    return False


def _to_finite_float(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{context}: expected numeric value, got bool {value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: non-numeric value {value!r}") from exc
    if math.isnan(num) or math.isinf(num):
        raise ValueError(f"{context}: NaN or infinite value is not allowed ({value!r})")
    return num


def _detect_and_normalize_scale(
    values: Sequence[float],
    *,
    context: str,
) -> Tuple[List[float], str]:
    """
    Detect whether accuracies are fractions in [0, 1] or percentages in [0, 100].

    Raises ValueError for negative values, values > 100, or mixed/ambiguous scales.
    Emits UserWarning when percentage values are normalized to fractions.
    """
    if not values:
        raise ValueError(f"{context}: accuracy list is empty")

    for v in values:
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"{context}: contains NaN/Inf accuracy {v!r}")
        if v < 0.0:
            raise ValueError(f"{context}: negative accuracy {v!r} is invalid")
        if v > 100.0:
            raise ValueError(f"{context}: accuracy {v!r} exceeds 100.0%")

    vmax = max(values)
    if vmax <= 1.0:
        return [float(v) for v in values], "fraction"

    # Reject clearly mixed values? E.g., values like 0.05..0.95 could legitimately
    # be percentages (0.5% accuracy), OR a mix of fraction and percentage.
    # Flag the suspicious case where some values look like fractions (0 < v <= 1)
    # and the median is <= 1 while max > 10.
    sorted_vals = sorted(values)
    median = sorted_vals[len(sorted_vals) // 2]
    if vmax > 10.0 and median <= 1.0:
        warnings.warn(
            f"{context}: values span <= 1.0 (median={median:.4f}) and > 10.0 "
            f"(max={vmax:.4f}); verify inputs do not mix fractions and percentages.",
            UserWarning,
            stacklevel=3,
        )

    warnings.warn(
        f"{context}: detected percentage scale (max={vmax:.4f} > 1.0); "
        "normalizing to fractions in [0, 1].",
        UserWarning,
        stacklevel=3,
    )
    return [float(v) / 100.0 for v in values], "percent"


def validate_and_build_matrix(
    raw_matrix: Sequence[Sequence[Any]],
    *,
    context: str = "ResultMatrix",
) -> Tuple[ResultMatrix, str]:
    """
    Validate a 2D lower-triangular accuracy matrix and return ``(ResultMatrix, scale)``.

    Checks:
      - non-empty square matrix (T x T)
      - upper triangle (j > i) must be empty / None / NaN (or strictly unset)
      - lower triangle (j <= i) must contain finite numeric entries (no missing/NaN/Inf)
      - fraction-vs-percentage detection and normalization to [0, 1]
    """
    if not raw_matrix:
        raise ValueError(f"{context}: matrix is empty")

    n_tasks = len(raw_matrix)
    lower_entries: List[Tuple[int, int, float]] = []

    for i, row in enumerate(raw_matrix):
        if len(row) != n_tasks:
            raise ValueError(
                f"{context}: row {i} has length {len(row)}, expected square {n_tasks}x{n_tasks} matrix"
            )
        for j, cell in enumerate(row):
            if j > i:
                if not _is_missing(cell):
                    # Some runners (e.g. run_finetune.py) initialize upper triangle to 0.0.
                    # Reject any non-zero upper-triangular entry as a lower-triangular violation.
                    val = _to_finite_float(cell, f"{context}[{i}][{j}]")
                    if val != 0.0:
                        raise ValueError(
                            f"{context}: upper-triangular entry [{i}][{j}]={val!r} must be empty/NaN (j <= i)"
                        )
            else:
                if _is_missing(cell):
                    raise ValueError(
                        f"{context}: missing or NaN lower-triangular entry [{i}][{j}]"
                    )
                lower_entries.append((i, j, _to_finite_float(cell, f"{context}[{i}][{j}]")))

    raw_vals = [entry[2] for entry in lower_entries]
    norm_vals, scale = _detect_and_normalize_scale(raw_vals, context=context)

    R = ResultMatrix(num_tasks=n_tasks)
    for (i, j, _), norm_v in zip(lower_entries, norm_vals):
        R.update(i, j, norm_v)
    return R, scale


def _normalize_optional_metric(value: Any, scale_hint: str, context: str) -> Optional[float]:
    if _is_missing(value):
        return None
    v = _to_finite_float(value, context)
    if v < 0.0 or v > 100.0:
        raise ValueError(f"{context}: out-of-range value {v!r} (expected [0, 1] or [0, 100])")
    if v > 1.0:
        return v / 100.0
    if scale_hint == "percent" and v > 0.0:
        # Match the matrix's detected percentage scale when matrix was in percent.
        return v / 100.0
    return v


def _validate_optional_nonneg(value: Any, context: str) -> Optional[float]:
    if _is_missing(value):
        return None
    v = _to_finite_float(value, context)
    if v < 0.0:
        raise ValueError(f"{context}: expected non-negative value, got {v!r}")
    return v


# ---------------------------------------------------------------------------
# Loaders (JSON, CSV, Directory)
# ---------------------------------------------------------------------------


def _parse_run_record(rec: Dict[str, Any], source: str) -> SeedRun:
    if "method" not in rec or not str(rec["method"]).strip():
        raise ValueError(f"{source}: missing required field 'method'")
    method = str(rec["method"]).strip()
    if "seed" not in rec or _is_missing(rec["seed"]):
        raise ValueError(f"{source} ({method}): missing required field 'seed'")
    try:
        seed = int(rec["seed"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} ({method}): invalid seed {rec['seed']!r}") from exc

    matrix_key = "R" if "R" in rec else ("matrix" if "matrix" in rec else None)
    if matrix_key is None:
        raise ValueError(f"{source} ({method}, seed={seed}): missing 'R' or 'matrix' field")

    context = f"{source}:{method}[seed={seed}]"
    R, scale = validate_and_build_matrix(rec[matrix_key], context=context)

    if "n_tasks" in rec and not _is_missing(rec["n_tasks"]):
        declared = int(rec["n_tasks"])
        if declared != R.num_tasks:
            raise ValueError(
                f"{context}: declared n_tasks={declared} does not match matrix size {R.num_tasks}"
            )

    til_raw = rec.get("TIL", rec.get("TIL_AA", rec.get("til")))
    til = _normalize_optional_metric(til_raw, scale, f"{context}.TIL")
    mem_raw = rec.get("memory_mb", rec.get("swr_buffer_mb"))
    memory_mb = _validate_optional_nonneg(mem_raw, f"{context}.memory_mb")
    peak_gpu_mb = _validate_optional_nonneg(rec.get("peak_gpu_mb"), f"{context}.peak_gpu_mb")
    peak_cpu_rss_mb = _validate_optional_nonneg(
        rec.get("peak_cpu_rss_mb"), f"{context}.peak_cpu_rss_mb"
    )

    return SeedRun(
        method=method,
        seed=seed,
        matrix=R,
        scale_detected=scale,
        til=til,
        memory_mb=memory_mb,
        peak_gpu_mb=peak_gpu_mb,
        peak_cpu_rss_mb=peak_cpu_rss_mb,
        source=source,
    )


def load_json_runs(path: Path) -> List[SeedRun]:
    """
    Load one or more SeedRun records from a JSON file.

    Supported layouts:
      1. Single run dict (matches ``run_finetune.py`` output): ``{"method": ..., "seed": ..., "R": [...]}``
      2. List of run dicts: ``[{"method": ..., "seed": ..., "R": [...]}, ...]``
      3. Dict with ``"runs"`` list: ``{"runs": [...]}``
      4. Dict with ``"methods"`` mapping: ``{"methods": {"m1": {"seeds": {"0": {"R": [...]}}}}}``
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    source = str(path)
    runs: List[SeedRun] = []

    if isinstance(data, list):
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"{source}[{idx}]: expected object, got {type(item).__name__}")
            runs.append(_parse_run_record(item, f"{source}[{idx}]"))
    elif isinstance(data, dict):
        if "runs" in data and isinstance(data["runs"], list):
            for idx, item in enumerate(data["runs"]):
                runs.append(_parse_run_record(item, f"{source}.runs[{idx}]"))
        elif "methods" in data and isinstance(data["methods"], dict):
            for method_name, method_body in data["methods"].items():
                if not isinstance(method_body, dict):
                    raise ValueError(f"{source}.methods.{method_name}: expected object")
                seeds_map = method_body.get("seeds", method_body)
                for seed_key, seed_body in seeds_map.items():
                    if not isinstance(seed_body, dict):
                        raise ValueError(
                            f"{source}.methods.{method_name}[{seed_key}]: expected object"
                        )
                    rec = {
                        "method": method_name,
                        "seed": seed_key,
                        "memory_mb": method_body.get("memory_mb"),
                        "peak_gpu_mb": method_body.get("peak_gpu_mb"),
                        "peak_cpu_rss_mb": method_body.get("peak_cpu_rss_mb"),
                        **seed_body,
                    }
                    runs.append(_parse_run_record(rec, f"{source}.methods.{method_name}[{seed_key}]"))
        else:
            runs.append(_parse_run_record(data, source))
    else:
        raise ValueError(f"{source}: unsupported JSON root type {type(data).__name__}")

    if not runs:
        raise ValueError(f"{source}: no runs found")
    return runs


def load_csv_runs(path: Path) -> List[SeedRun]:
    """
    Load lower-triangular ResultMatrix entries from a long-format CSV file.

    Required columns: ``method, seed, task_i, task_j, accuracy``
    Optional columns: ``til, memory_mb, peak_gpu_mb, peak_cpu_rss_mb``
    """
    required = {"method", "seed", "task_i", "task_j", "accuracy"}
    grouped: Dict[Tuple[str, int], Dict[Tuple[int, int], Any]] = {}
    meta: Dict[Tuple[str, int], Dict[str, Any]] = {}

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: CSV file is empty")
        missing_cols = required - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(f"{path}: missing required CSV columns: {sorted(missing_cols)}")

        for line_no, row in enumerate(reader, start=2):
            method = str(row["method"]).strip()
            if not method:
                raise ValueError(f"{path}:{line_no}: empty 'method'")
            seed = int(row["seed"])
            ti = int(row["task_i"])
            tj = int(row["task_j"])
            if ti < 0 or tj < 0:
                raise ValueError(f"{path}:{line_no}: negative task index ({ti}, {tj})")
            key = (method, seed)
            grouped.setdefault(key, {})
            if (ti, tj) in grouped[key]:
                raise ValueError(f"{path}:{line_no}: duplicate entry ({method}, seed={seed}, {ti}, {tj})")
            grouped[key][(ti, tj)] = row["accuracy"]

            m = meta.setdefault(key, {})
            for col in ("til", "TIL", "TIL_AA", "memory_mb", "swr_buffer_mb", "peak_gpu_mb", "peak_cpu_rss_mb"):
                if col in row and not _is_missing(row[col]):
                    m[col] = row[col]

    if not grouped:
        raise ValueError(f"{path}: no data rows found")

    runs: List[SeedRun] = []
    for (method, seed), cells in grouped.items():
        n_tasks = max(max(i, j) for i, j in cells.keys()) + 1
        raw_matrix: List[List[Any]] = [
            [None for _ in range(n_tasks)] for _ in range(n_tasks)
        ]
        for (ti, tj), val in cells.items():
            raw_matrix[ti][tj] = val
        rec: Dict[str, Any] = {"method": method, "seed": seed, "R": raw_matrix, **meta[(method, seed)]}
        runs.append(_parse_run_record(rec, str(path)))
    return runs


def load_runs(input_path: Path) -> List[SeedRun]:
    """Load and check uniqueness across JSON, CSV, or a directory of run files."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    runs: List[SeedRun] = []
    if input_path.is_dir():
        files = sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in {".json", ".csv"}
        )
        if not files:
            raise ValueError(f"No .json or .csv files found in directory: {input_path}")
        for fp in files:
            runs.extend(load_json_runs(fp) if fp.suffix.lower() == ".json" else load_csv_runs(fp))
    elif input_path.suffix.lower() == ".json":
        runs = load_json_runs(input_path)
    elif input_path.suffix.lower() == ".csv":
        runs = load_csv_runs(input_path)
    else:
        raise ValueError(f"Unsupported input format '{input_path.suffix}' (expected .json, .csv, or directory)")

    seen: set[Tuple[str, int]] = set()
    for r in runs:
        key = (r.method, r.seed)
        if key in seen:
            raise ValueError(f"Duplicate run for method={r.method!r}, seed={r.seed}")
        seen.add(key)
    return runs


# ---------------------------------------------------------------------------
# Metric computation & aggregation
# ---------------------------------------------------------------------------


def compute_bwt_fraction(R: ResultMatrix, k: int) -> Optional[float]:
    """
    Backward Transfer as a fraction in [-1, 1], matching
    ``experiments/stage1_split_cifar100/eval_baseline.py::compute_bwt`` (divided by 100).

    BWT_k = (1/k) * sum_{j=0}^{k-1} (R[k, j] - R[j, j])
    Returns None for k == 0 (fewer than 2 tasks).
    """
    if k < 1:
        return None
    if k >= R.num_tasks:
        raise IndexError(f"k={k} exceeds num_tasks-1={R.num_tasks-1}")
    diffs = [R.get(k, j) - R.get(j, j) for j in range(k)]
    return sum(diffs) / k


def compute_seed_metrics(run: SeedRun) -> SeedMetrics:
    """Compute AA, AIA, FM, BWT, TIL, New, Old, and final row for one SeedRun."""
    R = run.matrix
    T = R.num_tasks
    k = T - 1

    aa = compute_aa(R, k)
    aia = compute_aia(R, k)
    fm = compute_fm(R, k)
    bwt = compute_bwt_fraction(R, k)
    new_acc = R.get(k, k)
    old_acc = (sum(R.get(k, j) for j in range(k)) / k) if k >= 1 else None
    final_row = tuple(R.get(k, j) for j in range(T))

    return SeedMetrics(
        method=run.method,
        seed=run.seed,
        num_tasks=T,
        aa=aa,
        aia=aia,
        fm=fm,
        bwt=bwt,
        til=run.til,
        new_acc=new_acc,
        old_acc=old_acc,
        final_row=final_row,
        memory_mb=run.memory_mb,
        peak_gpu_mb=run.peak_gpu_mb,
        peak_cpu_rss_mb=run.peak_cpu_rss_mb,
        source=run.source,
    )


def summarize_values(values: Sequence[Optional[float]]) -> SummaryStat:
    """Compute mean and sample std (ddof=1), returning std=None when n < 2."""
    valid = [float(v) for v in values if v is not None and not math.isnan(v)]
    n = len(valid)
    if n == 0:
        return SummaryStat(n=0, mean=None, std=None)
    if n == 1:
        return SummaryStat(n=1, mean=valid[0], std=None)
    return SummaryStat(n=n, mean=statistics.mean(valid), std=statistics.stdev(valid))


def aggregate_methods(runs: Sequence[SeedRun]) -> Dict[str, MethodSummary]:
    """Group validated SeedRuns by method and aggregate metrics across seeds."""
    by_method: Dict[str, List[SeedMetrics]] = {}
    for run in runs:
        sm = compute_seed_metrics(run)
        by_method.setdefault(run.method, []).append(sm)

    summaries: Dict[str, MethodSummary] = {}
    for method, items in by_method.items():
        items.sort(key=lambda x: x.seed)
        num_tasks_set = {x.num_tasks for x in items}
        if len(num_tasks_set) != 1:
            raise ValueError(
                f"Method {method!r} has inconsistent task counts across seeds: {sorted(num_tasks_set)}"
            )
        T = items[0].num_tasks
        task_means: List[float] = []
        task_stds: List[Optional[float]] = []
        for j in range(T):
            st = summarize_values([x.final_row[j] for x in items])
            task_means.append(st.mean if st.mean is not None else float("nan"))
            task_stds.append(st.std)

        summaries[method] = MethodSummary(
            method=method,
            seeds=[x.seed for x in items],
            num_tasks=T,
            aa=summarize_values([x.aa for x in items]),
            aia=summarize_values([x.aia for x in items]),
            fm=summarize_values([x.fm for x in items]),
            bwt=summarize_values([x.bwt for x in items]),
            til=summarize_values([x.til for x in items]),
            new_acc=summarize_values([x.new_acc for x in items]),
            old_acc=summarize_values([x.old_acc for x in items]),
            memory_mb=summarize_values([x.memory_mb for x in items]),
            peak_gpu_mb=summarize_values([x.peak_gpu_mb for x in items]),
            peak_cpu_rss_mb=summarize_values([x.peak_cpu_rss_mb for x in items]),
            per_task_final_mean=task_means,
            per_task_final_std=task_stds,
            seed_metrics=items,
        )
    return summaries


# ---------------------------------------------------------------------------
# Student's t exact fallback + paired tests + p-value adjustments
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for the regularized incomplete beta function."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_pvalue_exact(t_stat: float, df: int) -> float:
    """Exact two-sided p-value for Student's t distribution without SciPy."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if math.isinf(t_stat):
        return 0.0
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    p = _regularized_incomplete_beta(x, df / 2.0, 0.5)
    return min(1.0, max(0.0, p))


def _student_t_cdf_exact(t_val: float, df: int) -> float:
    """Exact Student's t CDF without SciPy."""
    if t_val == 0.0:
        return 0.5
    half_tail = 0.5 * _student_t_two_sided_pvalue_exact(abs(t_val), df)
    return (1.0 - half_tail) if t_val > 0.0 else half_tail


def _student_t_ppf_exact(q: float, df: int) -> float:
    """Exact Student's t inverse CDF via bisection without SciPy."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"q must be in (0, 1), got {q}")
    if q == 0.5:
        return 0.0
    if q < 0.5:
        return -_student_t_ppf_exact(1.0 - q, df)

    lo = 0.0
    hi = 1.0
    while _student_t_cdf_exact(hi, df) < q:
        hi *= 2.0
        if hi > 1.0e9:
            break
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf_exact(mid, df) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1.0e-12 * max(1.0, mid):
            break
    return 0.5 * (lo + hi)


def student_t_two_sided_pvalue(
    t_stat: float,
    df: int,
    *,
    use_scipy: bool = True,
) -> Tuple[float, str]:
    """Return ``(two_sided_p, backend)`` using SciPy when available or exact fallback."""
    if use_scipy and _scipy_stats is not None:
        if math.isinf(t_stat):
            return 0.0, "scipy"
        return float(2.0 * _scipy_stats.t.sf(abs(t_stat), df)), "scipy"
    return _student_t_two_sided_pvalue_exact(t_stat, df), "exact_fallback"


def student_t_ppf(
    q: float,
    df: int,
    *,
    use_scipy: bool = True,
) -> Tuple[float, str]:
    """Return ``(t_quantile, backend)`` using SciPy when available or exact fallback."""
    if use_scipy and _scipy_stats is not None:
        return float(_scipy_stats.t.ppf(q, df)), "scipy"
    return _student_t_ppf_exact(q, df), "exact_fallback"


def holm_bonferroni(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """
    Holm-Bonferroni step-down adjusted p-values (FWER control).

    Preserves ``None`` entries in place and enforces monotonicity capped at 1.0.
    """
    indexed = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None]
    out: List[Optional[float]] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return out

    indexed.sort(key=lambda pair: pair[1])
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = (m - rank) * p_val
        running_max = max(running_max, adj)
        out[orig_idx] = min(1.0, max(0.0, running_max))
    return out


def benjamini_hochberg(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """
    Benjamini-Hochberg step-up adjusted p-values (FDR control).

    Preserves ``None`` entries in place and enforces monotonicity capped at 1.0.
    """
    indexed = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None]
    out: List[Optional[float]] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return out

    indexed.sort(key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        _, p_val = indexed[rank]
        q_val = (m / (rank + 1)) * p_val
        running_min = min(running_min, q_val)
        adjusted[rank] = min(1.0, max(0.0, running_min))
    for (orig_idx, _), adj in zip(indexed, adjusted):
        out[orig_idx] = adj
    return out


def paired_ttest(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    metric: str = "metric",
    method_a: str = "A",
    method_b: str = "B",
    common_seeds: Sequence[int] = (),
    alpha: float = 0.05,
    use_scipy: bool = True,
) -> PairedTestResult:
    """
    Run a two-sided paired t-test on ``values_a - values_b`` with Cohen's ``d_z``
    and a ``(1 - alpha)`` confidence interval for the mean paired difference.
    """
    if len(values_a) != len(values_b):
        raise ValueError("values_a and values_b must have the same length")
    n = len(values_a)
    seeds_tuple = tuple(common_seeds) if common_seeds else tuple(range(n))
    backend = "scipy" if (use_scipy and _scipy_stats is not None) else "exact_fallback"

    if n < 2:
        return PairedTestResult(
            metric=metric,
            method_a=method_a,
            method_b=method_b,
            common_seeds=seeds_tuple,
            n_pairs=n,
            df=None,
            mean_diff=(float(values_a[0] - values_b[0]) if n == 1 else None),
            std_diff=None,
            t_stat=None,
            p_value=None,
            alpha=alpha,
            backend=backend,
            status="insufficient_seeds",
        )

    diffs = [float(a) - float(b) for a, b in zip(values_a, values_b)]
    mean_d = statistics.mean(diffs)
    std_d = statistics.stdev(diffs)
    df = n - 1

    # Guard against IEEE 754 cancellation (e.g. 0.8 - 0.7 vs 0.6 - 0.5 -> std ~ 6e-17)
    if math.isclose(std_d, 0.0, abs_tol=1e-14):
        if math.isclose(mean_d, 0.0, abs_tol=1e-14):
            return PairedTestResult(
                metric=metric,
                method_a=method_a,
                method_b=method_b,
                common_seeds=seeds_tuple,
                n_pairs=n,
                df=df,
                mean_diff=0.0,
                std_diff=0.0,
                t_stat=0.0,
                p_value=1.0,
                cohens_dz=0.0,
                ci_low=0.0,
                ci_high=0.0,
                alpha=alpha,
                significant_raw=False,
                backend=backend,
                status="zero_variance",
            )
        t_inf = float("inf") if mean_d > 0.0 else float("-inf")
        return PairedTestResult(
            metric=metric,
            method_a=method_a,
            method_b=method_b,
            common_seeds=seeds_tuple,
            n_pairs=n,
            df=df,
            mean_diff=mean_d,
            std_diff=0.0,
            t_stat=t_inf,
            p_value=0.0,
            cohens_dz=None,
            ci_low=mean_d,
            ci_high=mean_d,
            alpha=alpha,
            significant_raw=True,
            backend=backend,
            status="zero_variance",
        )

    se = std_d / math.sqrt(n)
    t_stat = mean_d / se
    p_val, backend = student_t_two_sided_pvalue(t_stat, df, use_scipy=use_scipy)
    t_crit, _ = student_t_ppf(1.0 - alpha / 2.0, df, use_scipy=use_scipy)
    ci_low = mean_d - t_crit * se
    ci_high = mean_d + t_crit * se
    cohens_dz = mean_d / std_d

    return PairedTestResult(
        metric=metric,
        method_a=method_a,
        method_b=method_b,
        common_seeds=seeds_tuple,
        n_pairs=n,
        df=df,
        mean_diff=mean_d,
        std_diff=std_d,
        t_stat=t_stat,
        p_value=p_val,
        cohens_dz=cohens_dz,
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=alpha,
        significant_raw=(p_val < alpha),
        backend=backend,
        status="ok",
    )


def run_pairwise_comparisons(
    summaries: Dict[str, MethodSummary],
    *,
    metrics: Sequence[str] = ("AA", "FM"),
    alpha: float = 0.05,
    use_scipy: bool = True,
) -> List[PairedTestResult]:
    """
    Run all unique pairwise two-sided paired t-tests across methods on the
    specified metrics, applying Holm-Bonferroni and Benjamini-Hochberg
    adjustments across the full family of comparisons per metric.
    """
    method_names = list(summaries.keys())
    all_results: List[PairedTestResult] = []
    metric_attr = {"AA": "aa", "FM": "fm", "AIA": "aia", "BWT": "bwt", "New": "new_acc"}

    for metric in metrics:
        attr = metric_attr[metric]
        raw_results: List[PairedTestResult] = []
        for idx_a in range(len(method_names)):
            for idx_b in range(idx_a + 1, len(method_names)):
                ma = method_names[idx_a]
                mb = method_names[idx_b]
                map_a = {sm.seed: getattr(sm, attr) for sm in summaries[ma].seed_metrics}
                map_b = {sm.seed: getattr(sm, attr) for sm in summaries[mb].seed_metrics}
                common = sorted(
                    s for s in set(map_a) & set(map_b)
                    if map_a[s] is not None and map_b[s] is not None
                )
                # Order comparison as (second - first) when methods follow ascending
                # baseline -> improved order? Keep explicit (method_a - method_b) = (mb - ma)
                # so improvements over plain_head appear positive!
                vals_hi = [float(map_b[s]) for s in common]
                vals_lo = [float(map_a[s]) for s in common]
                raw_results.append(
                    paired_ttest(
                        vals_hi,
                        vals_lo,
                        metric=metric,
                        method_a=mb,
                        method_b=ma,
                        common_seeds=common,
                        alpha=alpha,
                        use_scipy=use_scipy,
                    )
                )

        p_raw = [r.p_value for r in raw_results]
        p_holm = holm_bonferroni(p_raw)
        p_bh = benjamini_hochberg(p_raw)

        for r, ph, pb in zip(raw_results, p_holm, p_bh):
            all_results.append(
                PairedTestResult(
                    metric=r.metric,
                    method_a=r.method_a,
                    method_b=r.method_b,
                    common_seeds=r.common_seeds,
                    n_pairs=r.n_pairs,
                    df=r.df,
                    mean_diff=r.mean_diff,
                    std_diff=r.std_diff,
                    t_stat=r.t_stat,
                    p_value=r.p_value,
                    p_holm=ph,
                    p_bh=pb,
                    cohens_dz=r.cohens_dz,
                    ci_low=r.ci_low,
                    ci_high=r.ci_high,
                    alpha=r.alpha,
                    significant_raw=r.significant_raw,
                    significant_holm=(ph < alpha) if ph is not None else None,
                    significant_bh=(pb < alpha) if pb is not None else None,
                    backend=r.backend,
                    status=r.status,
                )
            )

    return all_results


# ---------------------------------------------------------------------------
# Diagnostics: Old vs New trade-off, task-by-task deltas, memory efficiency
# ---------------------------------------------------------------------------


def build_tradeoff_diagnostics(summaries: Dict[str, MethodSummary]) -> List[Dict[str, Any]]:
    """
    Build Old-task (0..T-2) vs New-task (T-1) trade-off diagnostics per method.
    Exposes recency bias where a high New accuracy masks poor retention on old tasks.
    """
    rows: List[Dict[str, Any]] = []
    for ms in summaries.values():
        old_pct = ms.old_acc.mean * 100.0 if ms.old_acc.mean is not None else None
        new_pct = ms.new_acc.mean * 100.0 if ms.new_acc.mean is not None else None
        gap_pp = (new_pct - old_pct) if (new_pct is not None and old_pct is not None) else None
        if gap_pp is None:
            note = "single-task (no old tasks)"
        elif gap_pp >= 25.0:
            note = "strong recency bias"
        elif gap_pp >= 12.0:
            note = "moderate recency bias"
        elif gap_pp >= -5.0:
            note = "balanced retention/plasticity"
        else:
            note = "stability-biased (lower new-task plasticity)"
        rows.append(
            {
                "method": ms.method,
                "n_seeds": len(ms.seeds),
                "old_mean_pct": round(old_pct, 4) if old_pct is not None else None,
                "old_std_pct": (
                    round(ms.old_acc.std * 100.0, 4) if ms.old_acc.std is not None else None
                ),
                "new_mean_pct": round(new_pct, 4) if new_pct is not None else None,
                "new_std_pct": (
                    round(ms.new_acc.std * 100.0, 4) if ms.new_acc.std is not None else None
                ),
                "new_minus_old_pp": round(gap_pp, 4) if gap_pp is not None else None,
                "fm_mean_pct": round(ms.fm.mean * 100.0, 4) if ms.fm.mean is not None else None,
                "diagnostic": note,
            }
        )
    return rows


def build_task_delta_table(summaries: Dict[str, MethodSummary]) -> List[Dict[str, Any]]:
    """
    Build a task-by-task final-row (``R[T-1, j]``) comparison table.

    Uses ``drift_mapped``, ``stale_sleep``, and ``plain_head`` when present,
    otherwise compares all loaded methods against the first method.
    """
    if not summaries:
        return []
    task_counts = {ms.num_tasks for ms in summaries.values()}
    if len(task_counts) != 1:
        raise ValueError(
            f"Cannot build task-by-task delta table with differing task counts: {sorted(task_counts)}"
        )
    T = next(iter(task_counts))
    preferred = ["drift_mapped", "stale_sleep", "plain_head"]
    has_preferred = all(name in summaries for name in preferred)
    ordered = preferred if has_preferred else list(summaries.keys())

    rows: List[Dict[str, Any]] = []
    for j in range(T):
        role = "New" if j == T - 1 else "Old"
        row: Dict[str, Any] = {"task": j, "role": role}
        for name in ordered:
            val_pct = summaries[name].per_task_final_mean[j] * 100.0
            row[f"{name}_pct"] = round(val_pct, 4)
        if has_preferred:
            d_pct = summaries["drift_mapped"].per_task_final_mean[j] * 100.0
            s_pct = summaries["stale_sleep"].per_task_final_mean[j] * 100.0
            p_pct = summaries["plain_head"].per_task_final_mean[j] * 100.0
            row["drift_minus_stale_pp"] = round(d_pct - s_pct, 4)
            row["drift_minus_plain_pp"] = round(d_pct - p_pct, 4)
            row["stale_minus_plain_pp"] = round(s_pct - p_pct, 4)
        elif len(ordered) >= 2:
            base_name = ordered[0]
            base_pct = summaries[base_name].per_task_final_mean[j] * 100.0
            for name in ordered[1:]:
                val_pct = summaries[name].per_task_final_mean[j] * 100.0
                row[f"{name}_minus_{base_name}_pp"] = round(val_pct - base_pct, 4)
        rows.append(row)
    return rows


def build_memory_efficiency_table(
    summaries: Dict[str, MethodSummary],
    *,
    baseline_method: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Build an accuracy-gain-per-MB memory efficiency summary table.

    Uses ``baseline_method`` if specified, otherwise ``plain_head`` when present,
    otherwise the first method with the smallest recorded persistent memory.
    """
    if not summaries:
        return []
    if baseline_method is not None:
        if baseline_method not in summaries:
            raise ValueError(f"baseline_method={baseline_method!r} not found in loaded methods")
        base_name = baseline_method
    elif "plain_head" in summaries:
        base_name = "plain_head"
    else:
        with_mem = [
            (ms.memory_mb.mean, name)
            for name, ms in summaries.items()
            if ms.memory_mb.mean is not None
        ]
        base_name = min(with_mem)[1] if with_mem else next(iter(summaries.keys()))

    base = summaries[base_name]
    base_aa = base.aa.mean
    base_mem = base.memory_mb.mean

    rows: List[Dict[str, Any]] = []
    for name, ms in summaries.items():
        aa_pct = ms.aa.mean * 100.0 if ms.aa.mean is not None else None
        aa_gain_pp = (
            (ms.aa.mean - base_aa) * 100.0
            if (ms.aa.mean is not None and base_aa is not None)
            else None
        )
        mem_mb = ms.memory_mb.mean
        delta_mem = (
            (mem_mb - base_mem)
            if (mem_mb is not None and base_mem is not None)
            else None
        )
        if aa_gain_pp is not None and delta_mem is not None and delta_mem > 0.0:
            gain_per_mb: Optional[float] = aa_gain_pp / delta_mem
        else:
            gain_per_mb = None

        rows.append(
            {
                "method": name,
                "baseline_ref": base_name,
                "aa_mean_pct": round(aa_pct, 4) if aa_pct is not None else None,
                "aa_gain_pp": round(aa_gain_pp, 4) if aa_gain_pp is not None else None,
                "persistent_memory_mb": round(mem_mb, 6) if mem_mb is not None else None,
                "delta_memory_mb": round(delta_mem, 6) if delta_mem is not None else None,
                "aa_gain_per_mb": round(gain_per_mb, 4) if gain_per_mb is not None else None,
                "peak_gpu_mb": (
                    round(ms.peak_gpu_mb.mean, 2) if ms.peak_gpu_mb.mean is not None else None
                ),
                "peak_cpu_rss_mb": (
                    round(ms.peak_cpu_rss_mb.mean, 2)
                    if ms.peak_cpu_rss_mb.mean is not None
                    else None
                ),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Exporters: Markdown, LaTeX (booktabs), CSV, JSON
# ---------------------------------------------------------------------------


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
    }
    out = text
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def _fmt_num(val: Optional[float], decimals: int = 2, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    spec = f"+.{decimals}f" if signed else f".{decimals}f"
    return format(val, spec)


def _fmt_p(val: Optional[float]) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    if val < 1e-4:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _summary_stat_latex(stat: SummaryStat, decimals: int = 2) -> str:
    if stat.mean is None:
        return "--"
    m = stat.mean * 100.0
    if stat.std is None:
        return f"${m:.{decimals}f}$"
    s = stat.std * 100.0
    return f"${m:.{decimals}f} \\pm {s:.{decimals}f}$"


def render_markdown_report(
    summaries: Dict[str, MethodSummary],
    pairwise: Sequence[PairedTestResult],
    tradeoff: Sequence[Dict[str, Any]],
    task_deltas: Sequence[Dict[str, Any]],
    memory_eff: Sequence[Dict[str, Any]],
    *,
    alpha: float,
    source_label: str,
) -> str:
    ci_pct = int(round((1.0 - alpha) * 100))
    lines: List[str] = [
        "# Stage 1 Multi-Seed Statistical Evaluation Report",
        "",
        f"- **Source:** `{source_label}`",
        f"- **Significance level:** `alpha = {alpha:.3f}` ({ci_pct}% confidence interval)",
        f"- **Methods evaluated:** {', '.join(f'`{m}`' for m in summaries.keys())}",
        "",
        "## 1. Multi-Seed Summary (% mean ± sample std)",
        "",
        "| Method | Seeds | n | AA (%) | AIA (%) | FM (%) | BWT (%) | TIL (%) | Old (%) | New (%) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ms in summaries.values():
        seeds_str = ", ".join(str(s) for s in ms.seeds)
        lines.append(
            f"| `{ms.method}` | {seeds_str} | {len(ms.seeds)} | "
            f"{ms.aa.format_pct()} | {ms.aia.format_pct()} | {ms.fm.format_pct()} | "
            f"{ms.bwt.format_pct()} | {ms.til.format_pct()} | "
            f"{ms.old_acc.format_pct()} | {ms.new_acc.format_pct()} |"
        )

    lines.extend(
        [
            "",
            "## 2. Old-Task vs New-Task Trade-Off Diagnostic",
            "",
            "| Method | Old 0..T-2 (%) | New T-1 (%) | New − Old (pp) | FM (%) | Diagnostic |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in tradeoff:
        lines.append(
            f"| `{row['method']}` | {_fmt_num(row['old_mean_pct'])} | "
            f"{_fmt_num(row['new_mean_pct'])} | {_fmt_num(row['new_minus_old_pp'], signed=True)} | "
            f"{_fmt_num(row['fm_mean_pct'])} | {row['diagnostic']} |"
        )

    if task_deltas:
        cols = list(task_deltas[0].keys())
        lines.extend(["", "## 3. Task-by-Task Final Accuracy & Delta Table", ""])
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for row in task_deltas:
            formatted = []
            for c in cols:
                v = row[c]
                if c in {"task", "role"}:
                    formatted.append(str(v))
                elif c.endswith("_pp"):
                    formatted.append(_fmt_num(v, signed=True))
                else:
                    formatted.append(_fmt_num(v))
            lines.append("| " + " | ".join(formatted) + " |")

    lines.extend(
        [
            "",
            f"## 4. Pairwise Two-Sided Paired t-Tests (alpha = {alpha:.3f})",
            "",
            f"| Metric | Comparison (A − B) | n | Mean Diff (pp) | {ci_pct}% CI (pp) | t | p (raw) | p (Holm) | p (BH) | Cohen's d_z | Backend |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in pairwise:
        comp = f"`{r.method_a}` − `{r.method_b}`"
        if r.status == "insufficient_seeds":
            lines.append(
                f"| {r.metric} | {comp} | {r.n_pairs} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | {r.backend} |"
            )
            continue
        diff_pp = r.mean_diff * 100.0 if r.mean_diff is not None else None
        ci_str = (
            f"[{r.ci_low * 100.0:+.2f}, {r.ci_high * 100.0:+.2f}]"
            if r.ci_low is not None and r.ci_high is not None
            else "N/A"
        )
        t_str = (
            "inf"
            if (r.t_stat is not None and math.isinf(r.t_stat) and r.t_stat > 0)
            else "-inf"
            if (r.t_stat is not None and math.isinf(r.t_stat) and r.t_stat < 0)
            else _fmt_num(r.t_stat, 3)
        )
        lines.append(
            f"| {r.metric} | {comp} | {r.n_pairs} | {_fmt_num(diff_pp, signed=True)} | "
            f"{ci_str} | {t_str} | {_fmt_p(r.p_value)} | {_fmt_p(r.p_holm)} | "
            f"{_fmt_p(r.p_bh)} | {_fmt_num(r.cohens_dz, 2)} | {r.backend} |"
        )

    lines.extend(
        [
            "",
            "## 5. Memory Efficiency Summary (AA Gain per MB)",
            "",
            "| Method | Baseline Ref | AA (%) | AA Gain (pp) | Persistent Mem (MB) | Δ Mem (MB) | AA Gain / MB (pp/MB) | Peak GPU (MB) | Peak CPU RSS (MB) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in memory_eff:
        lines.append(
            f"| `{row['method']}` | `{row['baseline_ref']}` | {_fmt_num(row['aa_mean_pct'])} | "
            f"{_fmt_num(row['aa_gain_pp'], signed=True)} | "
            f"{_fmt_num(row['persistent_memory_mb'], 4)} | "
            f"{_fmt_num(row['delta_memory_mb'], 4, signed=True)} | "
            f"{_fmt_num(row['aa_gain_per_mb'], 2)} | "
            f"{_fmt_num(row['peak_gpu_mb'], 1)} | {_fmt_num(row['peak_cpu_rss_mb'], 1)} |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Accuracies are stored internally as fractions in `[0, 1]` matching `hippocortex.utils.metrics.ResultMatrix` and displayed as percentages.",
            "- With `n = 3` seeds (`df = 2`), paired t-tests have low statistical power; report confidence intervals and Cohen's `d_z` alongside adjusted p-values.",
            "- Single-seed methods (`n = 1`) omit sample standard deviation and paired test statistics rather than failing.",
            "",
        ]
    )
    return "\n".join(lines)


def render_latex_table(
    summaries: Dict[str, MethodSummary],
    memory_eff: Sequence[Dict[str, Any]],
) -> str:
    """Render a publication-ready LaTeX ``booktabs`` table."""
    mem_by_method = {row["method"]: row for row in memory_eff}
    lines: List[str] = [
        "% Generated by scripts/stage1_stats_report.py (requires \\usepackage{booktabs})",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Stage 1 Split-CIFAR100 multi-seed summary (mean $\pm$ sample std, in \%).}",
        r"\label{tab:stage1-multiseed}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Method & $n$ & AA & AIA & FM & BWT & Old & New & Mem (MB) \\",
        r"\midrule",
    ]
    for ms in summaries.values():
        mem_val = mem_by_method.get(ms.method, {}).get("persistent_memory_mb")
        mem_str = f"{mem_val:.2f}" if mem_val is not None else "--"
        lines.append(
            f"{_latex_escape(ms.method)} & {len(ms.seeds)} & "
            f"{_summary_stat_latex(ms.aa)} & {_summary_stat_latex(ms.aia)} & "
            f"{_summary_stat_latex(ms.fm)} & {_summary_stat_latex(ms.bwt)} & "
            f"{_summary_stat_latex(ms.old_acc)} & {_summary_stat_latex(ms.new_acc)} & "
            f"{mem_str} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_json_payload(
    summaries: Dict[str, MethodSummary],
    pairwise: Sequence[PairedTestResult],
    tradeoff: Sequence[Dict[str, Any]],
    task_deltas: Sequence[Dict[str, Any]],
    memory_eff: Sequence[Dict[str, Any]],
    *,
    alpha: float,
    source_label: str,
) -> Dict[str, Any]:
    def _stat_dict(st: SummaryStat, scale: float = 100.0) -> Dict[str, Any]:
        return {
            "n": st.n,
            "mean": round(st.mean * scale, 6) if st.mean is not None else None,
            "std": round(st.std * scale, 6) if st.std is not None else None,
        }

    methods_out: Dict[str, Any] = {}
    for name, ms in summaries.items():
        methods_out[name] = {
            "seeds": ms.seeds,
            "num_tasks": ms.num_tasks,
            "metrics_pct": {
                "AA": _stat_dict(ms.aa),
                "AIA": _stat_dict(ms.aia),
                "FM": _stat_dict(ms.fm),
                "BWT": _stat_dict(ms.bwt),
                "TIL": _stat_dict(ms.til),
                "Old": _stat_dict(ms.old_acc),
                "New": _stat_dict(ms.new_acc),
            },
            "memory": {
                "persistent_mb": _stat_dict(ms.memory_mb, scale=1.0),
                "peak_gpu_mb": _stat_dict(ms.peak_gpu_mb, scale=1.0),
                "peak_cpu_rss_mb": _stat_dict(ms.peak_cpu_rss_mb, scale=1.0),
            },
            "per_seed": [
                {
                    "seed": sm.seed,
                    "AA_pct": round(sm.aa * 100.0, 6),
                    "AIA_pct": round(sm.aia * 100.0, 6),
                    "FM_pct": round(sm.fm * 100.0, 6),
                    "BWT_pct": round(sm.bwt * 100.0, 6) if sm.bwt is not None else None,
                    "TIL_pct": round(sm.til * 100.0, 6) if sm.til is not None else None,
                    "Old_pct": round(sm.old_acc * 100.0, 6) if sm.old_acc is not None else None,
                    "New_pct": round(sm.new_acc * 100.0, 6),
                    "memory_mb": sm.memory_mb,
                    "peak_gpu_mb": sm.peak_gpu_mb,
                    "peak_cpu_rss_mb": sm.peak_cpu_rss_mb,
                }
                for sm in ms.seed_metrics
            ],
        }

    pairwise_out = [
        {
            "metric": r.metric,
            "method_a": r.method_a,
            "method_b": r.method_b,
            "common_seeds": list(r.common_seeds),
            "n_pairs": r.n_pairs,
            "df": r.df,
            "mean_diff_pp": round(r.mean_diff * 100.0, 6) if r.mean_diff is not None else None,
            "std_diff_pp": round(r.std_diff * 100.0, 6) if r.std_diff is not None else None,
            "ci_low_pp": round(r.ci_low * 100.0, 6) if r.ci_low is not None else None,
            "ci_high_pp": round(r.ci_high * 100.0, 6) if r.ci_high is not None else None,
            "t_stat": (
                None
                if r.t_stat is None
                else ("inf" if math.isinf(r.t_stat) and r.t_stat > 0 else "-inf" if math.isinf(r.t_stat) else round(r.t_stat, 6))
            ),
            "p_value": r.p_value,
            "p_holm": r.p_holm,
            "p_bh": r.p_bh,
            "cohens_dz": round(r.cohens_dz, 6) if r.cohens_dz is not None else None,
            "alpha": r.alpha,
            "significant_raw": r.significant_raw,
            "significant_holm": r.significant_holm,
            "significant_bh": r.significant_bh,
            "backend": r.backend,
            "status": r.status,
        }
        for r in pairwise
    ]

    return {
        "source": source_label,
        "alpha": alpha,
        "units": {"accuracy": "percent", "differences": "percentage_points", "memory": "MiB"},
        "methods": methods_out,
        "tradeoff_diagnostics": list(tradeoff),
        "task_deltas": list(task_deltas),
        "pairwise_tests": pairwise_out,
        "memory_efficiency": list(memory_eff),
    }


def export_reports(
    out_dir: Path,
    fmt: str,
    summaries: Dict[str, MethodSummary],
    pairwise: Sequence[PairedTestResult],
    tradeoff: Sequence[Dict[str, Any]],
    task_deltas: Sequence[Dict[str, Any]],
    memory_eff: Sequence[Dict[str, Any]],
    *,
    alpha: float,
    source_label: str,
) -> List[Path]:
    """Write requested report files to ``out_dir`` and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    formats = {"md", "latex", "csv", "json"} if fmt == "all" else {fmt}

    if "md" in formats:
        md_path = out_dir / "report.md"
        md_path.write_text(
            render_markdown_report(
                summaries, pairwise, tradeoff, task_deltas, memory_eff,
                alpha=alpha, source_label=source_label,
            ),
            encoding="utf-8",
        )
        written.append(md_path)

    if "latex" in formats:
        tex_path = out_dir / "report_table.tex"
        tex_path.write_text(render_latex_table(summaries, memory_eff), encoding="utf-8")
        written.append(tex_path)

    if "csv" in formats:
        summary_rows = [
            {
                "method": ms.method,
                "seeds": ",".join(str(s) for s in ms.seeds),
                "n_seeds": len(ms.seeds),
                "num_tasks": ms.num_tasks,
                "AA_mean_pct": round(ms.aa.mean * 100.0, 4) if ms.aa.mean is not None else "",
                "AA_std_pct": round(ms.aa.std * 100.0, 4) if ms.aa.std is not None else "",
                "AIA_mean_pct": round(ms.aia.mean * 100.0, 4) if ms.aia.mean is not None else "",
                "AIA_std_pct": round(ms.aia.std * 100.0, 4) if ms.aia.std is not None else "",
                "FM_mean_pct": round(ms.fm.mean * 100.0, 4) if ms.fm.mean is not None else "",
                "FM_std_pct": round(ms.fm.std * 100.0, 4) if ms.fm.std is not None else "",
                "BWT_mean_pct": round(ms.bwt.mean * 100.0, 4) if ms.bwt.mean is not None else "",
                "BWT_std_pct": round(ms.bwt.std * 100.0, 4) if ms.bwt.std is not None else "",
                "TIL_mean_pct": round(ms.til.mean * 100.0, 4) if ms.til.mean is not None else "",
                "TIL_std_pct": round(ms.til.std * 100.0, 4) if ms.til.std is not None else "",
                "Old_mean_pct": round(ms.old_acc.mean * 100.0, 4) if ms.old_acc.mean is not None else "",
                "Old_std_pct": round(ms.old_acc.std * 100.0, 4) if ms.old_acc.std is not None else "",
                "New_mean_pct": round(ms.new_acc.mean * 100.0, 4) if ms.new_acc.mean is not None else "",
                "New_std_pct": round(ms.new_acc.std * 100.0, 4) if ms.new_acc.std is not None else "",
            }
            for ms in summaries.values()
        ]
        summary_csv = out_dir / "summary.csv"
        _write_csv(
            summary_csv,
            summary_rows,
            [
                "method", "seeds", "n_seeds", "num_tasks",
                "AA_mean_pct", "AA_std_pct", "AIA_mean_pct", "AIA_std_pct",
                "FM_mean_pct", "FM_std_pct", "BWT_mean_pct", "BWT_std_pct",
                "TIL_mean_pct", "TIL_std_pct", "Old_mean_pct", "Old_std_pct",
                "New_mean_pct", "New_std_pct",
            ],
        )
        written.append(summary_csv)

        payload = build_json_payload(
            summaries, pairwise, tradeoff, task_deltas, memory_eff,
            alpha=alpha, source_label=source_label,
        )
        pairwise_csv = out_dir / "pairwise_stats.csv"
        _write_csv(
            pairwise_csv,
            payload["pairwise_tests"],
            [
                "metric", "method_a", "method_b", "n_pairs", "df",
                "mean_diff_pp", "std_diff_pp", "ci_low_pp", "ci_high_pp",
                "t_stat", "p_value", "p_holm", "p_bh", "cohens_dz",
                "significant_raw", "significant_holm", "significant_bh",
                "backend", "status",
            ],
        )
        written.append(pairwise_csv)

        if task_deltas:
            deltas_csv = out_dir / "task_deltas.csv"
            _write_csv(deltas_csv, task_deltas, list(task_deltas[0].keys()))
            written.append(deltas_csv)

        mem_csv = out_dir / "memory_efficiency.csv"
        _write_csv(
            mem_csv,
            memory_eff,
            [
                "method", "baseline_ref", "aa_mean_pct", "aa_gain_pp",
                "persistent_memory_mb", "delta_memory_mb", "aa_gain_per_mb",
                "peak_gpu_mb", "peak_cpu_rss_mb",
            ],
        )
        written.append(mem_csv)

    if "json" in formats:
        json_path = out_dir / "report.json"
        payload = build_json_payload(
            summaries, pairwise, tradeoff, task_deltas, memory_eff,
            alpha=alpha, source_label=source_label,
        )
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written.append(json_path)

    return written


# ---------------------------------------------------------------------------
# Built-in synthetic 3-seed demo matrices (offline, no W&B required)
# ---------------------------------------------------------------------------


def build_demo_runs() -> List[SeedRun]:
    """
    Return deterministic synthetic 3-seed (0, 10, 100), 5-task lower-triangular
    matrices illustrating:
      - ``plain_head``: strong newest-task accuracy, severe forgetting on old tasks
      - ``stale_sleep``: moderate recovery on old tasks, slight drift loss
      - ``drift_mapped``: balanced old-task retention and newest-task plasticity
    """
    base_matrices: Dict[str, List[List[Optional[float]]]] = {
        "plain_head": [
            [0.86, None, None, None, None],
            [0.42, 0.84, None, None, None],
            [0.28, 0.39, 0.83, None, None],
            [0.21, 0.27, 0.41, 0.85, None],
            [0.18, 0.22, 0.26, 0.38, 0.84],
        ],
        "stale_sleep": [
            [0.86, None, None, None, None],
            [0.72, 0.80, None, None, None],
            [0.64, 0.66, 0.78, None, None],
            [0.58, 0.59, 0.63, 0.79, None],
            [0.52, 0.54, 0.56, 0.61, 0.77],
        ],
        "drift_mapped": [
            [0.86, None, None, None, None],
            [0.78, 0.81, None, None, None],
            [0.73, 0.74, 0.79, None, None],
            [0.69, 0.70, 0.72, 0.80, None],
            [0.66, 0.67, 0.68, 0.71, 0.78],
        ],
    }
    # Deterministic per-task offsets so both AA and FM exhibit realistic seed variance
    # (positive drift/forgetting variance instead of a degenerate 0.00 std).
    seed_offsets: Dict[str, Dict[int, float]] = {
        "plain_head": {0: 0.000, 10: -0.012, 100: 0.009},
        "stale_sleep": {0: 0.000, 10: -0.008, 100: 0.011},
        "drift_mapped": {0: 0.000, 10: -0.006, 100: 0.013},
    }
    row_jitter: Dict[str, Dict[int, float]] = {
        "plain_head": {0: 0.0, 10: -0.004, 100: 0.003},
        "stale_sleep": {0: 0.0, 10: -0.002, 100: 0.002},
        "drift_mapped": {0: 0.0, 10: -0.001, 100: 0.001},
    }
    meta = {
        "plain_head": {"til": 0.88, "memory_mb": 0.0, "peak_gpu_mb": 1820.0, "peak_cpu_rss_mb": 1410.0},
        "stale_sleep": {"til": 0.88, "memory_mb": 1.25, "peak_gpu_mb": 1910.0, "peak_cpu_rss_mb": 1485.0},
        "drift_mapped": {"til": 0.89, "memory_mb": 1.60, "peak_gpu_mb": 1955.0, "peak_cpu_rss_mb": 1520.0},
    }

    runs: List[SeedRun] = []
    for method, mat in base_matrices.items():
        for seed in (0, 10, 100):
            off = seed_offsets[method][seed]
            rj = row_jitter[method][seed]
            shifted = [
                [
                    None
                    if cell is None
                    else round(min(1.0, max(0.0, cell + off + (i - j) * rj)), 4)
                    for j, cell in enumerate(row)
                ]
                for i, row in enumerate(mat)
            ]
            R, scale = validate_and_build_matrix(shifted, context=f"demo:{method}[seed={seed}]")
            m = meta[method]
            runs.append(
                SeedRun(
                    method=method,
                    seed=seed,
                    matrix=R,
                    scale_detected=scale,
                    til=round(min(1.0, max(0.0, m["til"] + off * 0.5)), 4),
                    memory_mb=m["memory_mb"],
                    peak_gpu_mb=m["peak_gpu_mb"] + (seed % 7) * 2.5,
                    peak_cpu_rss_mb=m["peak_cpu_rss_mb"] + (seed % 5) * 3.0,
                    source="demo",
                )
            )
    return runs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 1 multi-seed continual-learning statistical evaluation CLI (offline)."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--input",
        type=Path,
        help="Path to JSON/CSV file or directory of run files with ResultMatrix entries.",
    )
    src.add_argument(
        "--demo",
        action="store_true",
        help="Run on built-in synthetic 3-seed matrices with known values (no W&B needed).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/stage1_split_cifar100/stats_report"),
        help="Output directory for generated reports.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level for paired t-tests and confidence intervals (default: 0.05).",
    )
    parser.add_argument(
        "--format",
        choices=("md", "latex", "csv", "json", "all"),
        default="all",
        help="Export format (default: all).",
    )
    return parser


def _print_summary(summaries: Dict[str, MethodSummary]) -> None:
    print("Stage 1 Multi-Seed Summary (% mean ± sample std)")
    print("-" * 88)
    print(
        f"{'Method':<16} {'n':>2} {'AA':>14} {'AIA':>14} {'FM':>14} {'BWT':>14} {'New':>12}"
    )
    print("-" * 88)
    for ms in summaries.values():
        print(
            f"{ms.method:<16} {len(ms.seeds):>2} "
            f"{ms.aa.format_pct():>14} {ms.aia.format_pct():>14} "
            f"{ms.fm.format_pct():>14} {ms.bwt.format_pct():>14} "
            f"{ms.new_acc.format_pct():>12}"
        )


def _print_pairwise(results: Sequence[PairedTestResult], alpha: float) -> None:
    if not results:
        return
    ci_pct = int(round((1.0 - alpha) * 100))
    print(f"\nPairwise Two-Sided Paired t-Tests (alpha={alpha:.3f}, diffs in percentage points)")
    print("-" * 108)
    print(
        f"{'Metric':<6} {'Comparison (A - B)':<28} {'n':>2} {'Diff (pp)':>10} "
        f"{f'{ci_pct}% CI':>16} {'t':>8} {'p':>9} {'p_holm':>9} {'p_bh':>9} {'d_z':>7}"
    )
    print("-" * 108)
    for r in results:
        comp = f"{r.method_a} - {r.method_b}"
        if r.status == "insufficient_seeds":
            print(f"{r.metric:<6} {comp:<28} {r.n_pairs:>2} {'N/A (n<2)':>10}")
            continue
        diff_pp = r.mean_diff * 100.0 if r.mean_diff is not None else float("nan")
        ci_str = (
            f"[{r.ci_low * 100.0:.2f}, {r.ci_high * 100.0:.2f}]"
            if r.ci_low is not None and r.ci_high is not None
            else "N/A"
        )
        t_str = f"{r.t_stat:.3f}" if r.t_stat is not None else "N/A"
        p_str = f"{r.p_value:.4g}" if r.p_value is not None else "N/A"
        ph_str = f"{r.p_holm:.4g}" if r.p_holm is not None else "N/A"
        pb_str = f"{r.p_bh:.4g}" if r.p_bh is not None else "N/A"
        dz_str = f"{r.cohens_dz:.2f}" if r.cohens_dz is not None else "N/A"
        print(
            f"{r.metric:<6} {comp:<28} {r.n_pairs:>2} {diff_pp:>+10.2f} "
            f"{ci_str:>16} {t_str:>8} {p_str:>9} {ph_str:>9} {pb_str:>9} {dz_str:>7}"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not (0.0 < args.alpha < 1.0):
        parser.error(f"--alpha must be in (0, 1), got {args.alpha}")

    runs = build_demo_runs() if args.demo else load_runs(args.input)
    source_label = "demo" if args.demo else str(args.input)
    summaries = aggregate_methods(runs)
    pairwise = run_pairwise_comparisons(summaries, metrics=("AA", "FM"), alpha=args.alpha)
    tradeoff = build_tradeoff_diagnostics(summaries)
    task_deltas = build_task_delta_table(summaries)
    memory_eff = build_memory_efficiency_table(summaries)

    _print_summary(summaries)
    _print_pairwise(pairwise, args.alpha)

    written = export_reports(
        args.out_dir,
        args.format,
        summaries,
        pairwise,
        tradeoff,
        task_deltas,
        memory_eff,
        alpha=args.alpha,
        source_label=source_label,
    )
    print("\nWrote report artifacts:")
    for path in written:
        print(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
