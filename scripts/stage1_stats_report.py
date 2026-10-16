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
    row_jitter: Dict[int, float] = {0: 0.0, 10: -0.004, 100: 0.003}
    meta = {
        "plain_head": {"til": 0.88, "memory_mb": 0.0, "peak_gpu_mb": 1820.0, "peak_cpu_rss_mb": 1410.0},
        "stale_sleep": {"til": 0.88, "memory_mb": 1.25, "peak_gpu_mb": 1910.0, "peak_cpu_rss_mb": 1485.0},
        "drift_mapped": {"til": 0.89, "memory_mb": 1.60, "peak_gpu_mb": 1955.0, "peak_cpu_rss_mb": 1520.0},
    }

    runs: List[SeedRun] = []
    for method, mat in base_matrices.items():
        for seed in (0, 10, 100):
            off = seed_offsets[method][seed]
            rj = row_jitter[seed]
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not (0.0 < args.alpha < 1.0):
        parser.error(f"--alpha must be in (0, 1), got {args.alpha}")

    runs = build_demo_runs() if args.demo else load_runs(args.input)
    summaries = aggregate_methods(runs)
    _print_summary(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
