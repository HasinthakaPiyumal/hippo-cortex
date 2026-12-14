"""
Baseline evaluation script — produces results/stage1_split_cifar100/baselines.csv.

OWNER: Thagya Kavindi

Primary source: W&B (reads per-task rows from a finished run via the public API).
Fallback source: log file (regex parser for Mamba-CL task-result lines).

Usage — W&B:
    python experiments/stage1_split_cifar100/eval_baseline.py \\
        --wandb_run hasinthakapiyumal-uok/inf-ssm-baseline/d591d88c21e6 --method inf_ssm

Usage — log fallback:
    python experiments/stage1_split_cifar100/eval_baseline.py \\
        --log path/to/run.log --method mamba_cl

Multiple methods in one call (mix sources freely):
    python experiments/stage1_split_cifar100/eval_baseline.py \\
        --wandb_run hasinthakapiyumal-uok/mamba-cl-baseline/abc123 --method mamba_cl \\
        --log logs/inf_ssm.log --method inf_ssm

W&B API key:
    Set WANDB_API_KEY env var (local login or Kaggle secret). Never commit it.

Output CSV columns:
    method, n_tasks, AA, AIA, FM, source, eval_date

Main comparison table (Paper 1):
    python experiments/stage1_split_cifar100/eval_baseline.py --table \\
        --wandb_run hasinthakapiyumal-uok/inf-ssm-baseline/d591d88c21e6 --method inf_ssm \\
        --wandb_run hasinthakapiyumal-uok/mamba-cl-baseline/3388e092e0b1 --method mamba_cl_shared_head
Writes results/stage1_split_cifar100/main_table.md and .csv with columns
Method, AA, AIA, FM, BWT, TIL, #seeds, plus acc_curve.png.

HippoCortex (--method hippocortex):
    One run of baselines/inf-ssm/train_eval.py --cl_method hippocortex produces MANY
    rows: the training head itself (label "Mamba-CL (ours, same run)") plus one row
    per sleep variant found in the run (sleep/<variant>/AA, ..., discovered from the
    run — not hard-coded). Repeat --wandb_run/--method hippocortex for extra seeds;
    rows with the same label are combined into mean ± std over seeds (#seeds column).
        python experiments/stage1_split_cifar100/eval_baseline.py --table \\
            --wandb_run hasinthakapiyumal-uok/hippocortex-stage1/<seed0> --method hippocortex \\
            --wandb_run hasinthakapiyumal-uok/hippocortex-stage1/<seed10> --method hippocortex \\
            --wandb_run hasinthakapiyumal-uok/hippocortex-stage1/<seed100> --method hippocortex
    Also writes acc_matrix_heatmap.png: the training head vs. the best class_lowrank_ldc*
    variant (highest mean AA), side by side — only when at least one is present.

NOTE on BWT: only available when the run logs the per-task accuracy matrix —
`test/class_<i>_acc` columns (Inf-SSM-protocol baseline runs: seq, inf_ssm,
mamba_cl_shared_head, and the hippocortex training head) or `sleep/<variant>/class_<i>_acc`
columns (HippoCortex's sleep-phase head copies). Mamba-CL's own protocol does not log
this matrix to W&B, so BWT is None for --method mamba_cl.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import statistics
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SAVE_DIR = Path("results/stage1_split_cifar100")

HIPPOCORTEX_METHOD = "hippocortex"
HIPPOCORTEX_TRAINING_LABEL = "Mamba-CL (ours, same run)"

# ---------------------------------------------------------------------------
# Column name mapping per W&B project → common names (AA, AIA, FM)
# ---------------------------------------------------------------------------
# Each entry: wandb_key -> common_key
_WANDB_KEY_MAP: Dict[str, Dict[str, str]] = {
    "mamba_cl": {
        "task": "task",
        "class_inc_last_acc": "AA",
        "class_inc_last_forg": "FM",
    },
    "inf_ssm": {
        "task": "task",
        "AA": "AA",
        "AIA": "AIA",
        "FM": "FM",
        "TIL_AA": "TIL",
    },
}

# Fallback for unknown methods — try these common key names
_WANDB_FALLBACK_KEYS = {
    "task": "task",
    "AA": "AA",
    "AIA": "AIA",
    "FM": "FM",
    "TIL_AA": "TIL",
    "class_inc_last_acc": "AA",
    "class_inc_last_forg": "FM",
}

# Per-task accuracy matrix, logged by inf-ssm-protocol runs (seq, inf_ssm,
# mamba_cl_shared_head, and the hippocortex training head) as test/class_<i>_acc,
# and by HippoCortex's run.py as acc/task_<i>: row at task t holds one of these
# for i in 0..t.
_MATRIX_KEY_PATTERNS = [
    re.compile(r"^test/class_(\d+)_acc$"),
    re.compile(r"^acc/task_(\d+)$"),
]

# HippoCortex sleep-phase head copies: sleep/<variant>/AA|AIA|FM|TIL and
# sleep/<variant>/class_<i>_acc, logged alongside the training head's own keys.
_SLEEP_METRIC_RE = re.compile(r"^sleep/([^/]+)/(AA|AIA|FM|TIL)$")
_SLEEP_CLASS_ACC_RE = re.compile(r"^sleep/([^/]+)/class_(\d+)_acc$")
_SLEEP_TRIVIAL_MAP = {"AA": "AA", "AIA": "AIA", "FM": "FM", "TIL": "TIL"}

# ---------------------------------------------------------------------------
# Log-file parser (kept as fallback)
# ---------------------------------------------------------------------------
_TASK_LINE_RE = re.compile(
    r"Results of task \[(\d+)\].*?"
    r"class_inc_last_acc:\s*([\d.]+)%.*?"
    r"class_inc_last_forg:\s*([\d.]+)%"
)


def parse_log(log_path: Path) -> List[Tuple[int, float, float]]:
    """
    Return [(task_id, acc_pct, forg_pct), ...] in log order (1-indexed task_id).
    acc and forg are percentages, e.g. 91.20 not 0.9120.
    """
    records: List[Tuple[int, float, float]] = []
    text = log_path.read_text(encoding="utf-8", errors="replace")
    for m in _TASK_LINE_RE.finditer(text):
        records.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    return records


def extract_final_metrics_from_log(
    records: List[Tuple[int, float, float]],
) -> Dict[str, object]:
    """Return {AA, FM, n_tasks} from the last log entry."""
    if not records:
        raise ValueError("No task-result lines found in the log.")
    task_id, aa_pct, fm_pct = records[-1]
    return {"AA": aa_pct, "AIA": None, "FM": fm_pct, "TIL": None, "BWT": None,
            "n_tasks": task_id, "records": records, "matrix": {}}


# ---------------------------------------------------------------------------
# W&B reader — shared helpers
# ---------------------------------------------------------------------------
def _map_row(row: dict, mapping: Dict[str, str]) -> Dict[str, float]:
    """Map a W&B history row's keys to common names, scaling fractions to percent."""
    mapped = {}
    for wk, ck in mapping.items():
        if ck == "task" or wk not in row or row[wk] is None:
            continue
        v = float(row[wk])
        # W&B may log fractions (0–1); convert to percentage
        if v <= 1.0:
            v *= 100.0
        mapped[ck] = v
    return mapped


def _matrix_row(row: dict) -> Dict[int, float]:
    """Extract {task_j: accuracy} from any of _MATRIX_KEY_PATTERNS present in `row`."""
    class_row: Dict[int, float] = {}
    for k, v in row.items():
        if v is None:
            continue
        for pattern in _MATRIX_KEY_PATTERNS:
            m = pattern.match(k)
            if m is not None:
                class_row[int(m.group(1))] = float(v)
                break
    return class_row


def _build_result(
    rows_by_task: Dict[int, Dict[str, float]],
    class_accs_by_task: Dict[int, Dict[int, float]],
) -> Dict[str, object]:
    sorted_tasks = sorted(rows_by_task.keys())
    records = [(t, rows_by_task[t]["AA"], rows_by_task[t].get("FM", float("nan")))
               for t in sorted_tasks]
    last = rows_by_task[sorted_tasks[-1]]
    return {
        "AA": last["AA"],
        "AIA": last.get("AIA"),
        "FM": last.get("FM"),
        "TIL": last.get("TIL"),
        "BWT": compute_bwt(class_accs_by_task),
        "n_tasks": len(sorted_tasks),
        "records": records,
        "matrix": class_accs_by_task,
    }


# ---------------------------------------------------------------------------
# W&B reader — single-row-per-run methods (inf_ssm, mamba_cl, ...)
# ---------------------------------------------------------------------------
def fetch_wandb_run(run_path: str, method: str) -> Dict[str, object]:
    """
    Pull per-task rows from a W&B run and return:
        {"AA": float, "AIA": float|None, "FM": float, "n_tasks": int,
         "records": [(task_id, AA_pct, FM_pct), ...], "matrix": {...}}

    run_path: "entity/project/run_id"
    Reads WANDB_API_KEY from the environment (wandb login also works).
    If a task appears more than once (resumed session), keeps the last row.
    """
    try:
        import wandb
    except ImportError:
        raise ImportError("wandb is not installed. Run: pip install wandb")

    api = wandb.Api(api_key=os.environ.get("WANDB_API_KEY"))
    run = api.run(run_path)

    key_map = _WANDB_KEY_MAP.get(method, _WANDB_FALLBACK_KEYS)
    needed_wandb_keys = list(key_map.keys())

    # Scan every row, with no `keys=` filter: W&B returns only rows that hold
    # ALL the keys asked for, so a run that logs other key names would come
    # back empty. Mamba-CL trained with the Inf-SSM code (--cl_method mamba_cl,
    # the shared-head protocol) logs AA/AIA/FM, not class_inc_last_*; rows
    # that miss the method's keys are read with the fallback map instead.
    task_key = "task"
    rows_by_task: Dict[int, Dict[str, float]] = {}
    class_accs_by_task: Dict[int, Dict[int, float]] = {}

    for row in run.scan_history():
        if task_key not in row or row[task_key] is None:
            continue
        try:
            task_id = int(row[task_key])
        except (TypeError, ValueError):
            continue
        mapped = _map_row(row, key_map)
        if "AA" not in mapped:
            mapped = _map_row(row, _WANDB_FALLBACK_KEYS)
        if "AA" in mapped:
            rows_by_task[task_id] = mapped  # last row for this task wins

        class_row = _matrix_row(row)
        if class_row:
            class_accs_by_task[task_id] = class_row  # last row wins, same as above

    if not rows_by_task:
        raise ValueError(
            f"No per-task rows with key 'AA' found in W&B run {run_path}.\n"
            f"Keys seen: {needed_wandb_keys}. "
            "Check that the run has finished at least one task."
        )

    return _build_result(rows_by_task, class_accs_by_task)


# ---------------------------------------------------------------------------
# W&B reader — HippoCortex: one run -> training head + every sleep variant
# ---------------------------------------------------------------------------
def fetch_hippocortex_run(run_path: str) -> Dict[str, Dict[str, object]]:
    """
    Pull the training head and every sleep variant from ONE HippoCortex W&B run
    (baselines/inf-ssm/train_eval.py --cl_method hippocortex).

    Returns {label: {"AA", "AIA", "FM", "TIL", "BWT", "n_tasks", "records", "matrix"}}:
    one entry for the training head (HIPPOCORTEX_TRAINING_LABEL) and one per sleep
    variant found in the run (sleep/<v>/AA, ...) — the variant set is discovered
    from the run, never hard-coded.
    """
    try:
        import wandb
    except ImportError:
        raise ImportError("wandb is not installed. Run: pip install wandb")

    api = wandb.Api(api_key=os.environ.get("WANDB_API_KEY"))
    run = api.run(run_path)

    task_key = "task"
    training_key_map = _WANDB_KEY_MAP["inf_ssm"]  # same AA/AIA/FM/TIL_AA shape

    rows_by_task: Dict[int, Dict[str, float]] = {}
    class_accs_by_task: Dict[int, Dict[int, float]] = {}
    sleep_rows_by_task: Dict[str, Dict[int, Dict[str, float]]] = {}
    sleep_class_accs_by_task: Dict[str, Dict[int, Dict[int, float]]] = {}

    for row in run.scan_history():
        if task_key not in row or row[task_key] is None:
            continue
        try:
            task_id = int(row[task_key])
        except (TypeError, ValueError):
            continue

        mapped = _map_row(row, training_key_map)
        if "AA" in mapped:
            rows_by_task[task_id] = mapped

        class_row = _matrix_row(row)
        if class_row:
            class_accs_by_task[task_id] = class_row

        variant_subrows: Dict[str, Dict[str, float]] = {}
        for k, v in row.items():
            if v is None:
                continue
            m = _SLEEP_METRIC_RE.match(k)
            if m is not None:
                variant, metric = m.groups()
                variant_subrows.setdefault(variant, {})[metric] = v
        for variant, subrow in variant_subrows.items():
            mapped_v = _map_row(subrow, _SLEEP_TRIVIAL_MAP)
            if "AA" in mapped_v:
                sleep_rows_by_task.setdefault(variant, {})[task_id] = mapped_v

        variant_class_rows: Dict[str, Dict[int, float]] = {}
        for k, v in row.items():
            if v is None:
                continue
            m = _SLEEP_CLASS_ACC_RE.match(k)
            if m is not None:
                variant, i = m.group(1), int(m.group(2))
                variant_class_rows.setdefault(variant, {})[i] = float(v)
        for variant, class_row_v in variant_class_rows.items():
            sleep_class_accs_by_task.setdefault(variant, {})[task_id] = class_row_v

    if not rows_by_task:
        raise ValueError(
            f"No per-task rows with key 'AA' found in W&B run {run_path}.\n"
            "Check that the run has finished at least one task."
        )

    results = {HIPPOCORTEX_TRAINING_LABEL: _build_result(rows_by_task, class_accs_by_task)}
    for variant in sorted(sleep_rows_by_task):
        results[variant] = _build_result(
            sleep_rows_by_task[variant], sleep_class_accs_by_task.get(variant, {})
        )
    return results


def compute_bwt(class_accs_by_task: Dict[int, Dict[int, float]]) -> Optional[float]:
    """
    Backward Transfer, in percentage points: mean over tasks i (all but the
    last) of (accuracy on task i after the final task) - (accuracy on task i
    right after training task i).

    class_accs_by_task[t][i] = fraction accuracy on task i after training
    task t (i <= t), as logged under test/class_<i>_acc (or equivalent).
    Returns None if fewer than 2 tasks have a recorded matrix row.
    """
    if len(class_accs_by_task) < 2:
        return None
    sorted_tasks = sorted(class_accs_by_task.keys())
    last_row = class_accs_by_task[sorted_tasks[-1]]
    diffs = []
    for i in sorted_tasks[:-1]:
        diag = class_accs_by_task.get(i, {}).get(i)
        final = last_row.get(i)
        if diag is not None and final is not None:
            diffs.append(final - diag)
    if not diffs:
        return None
    return (sum(diffs) / len(diffs)) * 100.0


# ---------------------------------------------------------------------------
# Multi-seed aggregation
# ---------------------------------------------------------------------------
def _fmt_mean_std(values: List[float]) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return ""
    if len(values) == 1:
        return f"{values[0]:.2f}"
    return f"{statistics.mean(values):.2f} ± {statistics.pstdev(values):.2f}"


def aggregate_seeds(results: List[Dict[str, object]]) -> Dict[str, object]:
    """
    Combine one row's results across one or more seed runs: mean ± std per
    metric (plain value when there is only one seed), the seed count, and
    task-wise mean AA/FM records (for the AA-after-each-task figure).
    """
    aa_str = _fmt_mean_std([r["AA"] for r in results if r.get("AA") is not None])
    aia_str = _fmt_mean_std([r["AIA"] for r in results if r.get("AIA") is not None])
    fm_str = _fmt_mean_std([r["FM"] for r in results if r.get("FM") is not None])
    til_str = _fmt_mean_std([r["TIL"] for r in results if r.get("TIL") is not None])
    bwt_str = _fmt_mean_std([r["BWT"] for r in results if r.get("BWT") is not None])

    aa_means = [r["AA"] for r in results if r.get("AA") is not None]
    aa_mean = statistics.mean(aa_means) if aa_means else None

    per_task_aa: Dict[int, List[float]] = {}
    per_task_fm: Dict[int, List[float]] = {}
    for r in results:
        for t, aa, fm in r["records"]:
            per_task_aa.setdefault(t, []).append(aa)
            if fm == fm:  # not NaN
                per_task_fm.setdefault(t, []).append(fm)
    mean_records = [
        (t, statistics.mean(per_task_aa[t]),
         statistics.mean(per_task_fm[t]) if per_task_fm.get(t) else float("nan"))
        for t in sorted(per_task_aa)
    ]

    return {
        "AA": aa_str, "AIA": aia_str, "FM": fm_str, "TIL": til_str, "BWT": bwt_str,
        "AA_mean": aa_mean,
        "n_seeds": len(results),
        "n_tasks": max((r["n_tasks"] for r in results), default=0),
        "records": mean_records,
        "matrices": [r["matrix"] for r in results if r.get("matrix")],
    }


# ---------------------------------------------------------------------------
# Accuracy-matrix heatmap
# ---------------------------------------------------------------------------
def class_accs_to_matrix(class_accs_by_task: Dict[int, Dict[int, float]], n_tasks: int) -> np.ndarray:
    """Dense (n_tasks, n_tasks) percentage matrix; unset entries are NaN."""
    M = np.full((n_tasks, n_tasks), np.nan)
    for t, row in class_accs_by_task.items():
        if t >= n_tasks:
            continue
        for i, v in row.items():
            if i >= n_tasks:
                continue
            M[t, i] = v * 100.0 if v <= 1.0 else v
    return M


def mean_matrix(matrices: List[np.ndarray]) -> np.ndarray:
    """Element-wise mean over seeds, ignoring NaNs (unset entries stay NaN)."""
    import warnings

    stacked = np.stack(matrices, axis=0)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        # Upper-triangle (not-yet-evaluated) entries are NaN in every seed at the
        # same position — nanmean's "empty slice" warning there is expected, not a bug.
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        return np.nanmean(stacked, axis=0)


def plot_matrix_heatmaps(
    matrix_a: np.ndarray, label_a: str,
    matrix_b: np.ndarray, label_b: str,
    plot_path: Path,
) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, M, label in ((axes[0], matrix_a, label_a), (axes[1], matrix_b, label_b)):
        im = ax.imshow(M, vmin=0, vmax=100, cmap="viridis")
        ax.set_title(label)
        ax.set_xlabel("Evaluated task")
        ax.set_ylabel("After training task")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot → {plot_path}")


def best_ldc_label(aggregates: Dict[str, Dict[str, object]]) -> Optional[str]:
    """The sleep variant whose name contains 'ldc' with the highest mean AA, or None."""
    candidates = [
        (label, agg["AA_mean"]) for label, agg in aggregates.items()
        if "ldc" in label.lower() and agg.get("AA_mean") is not None
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda lc: lc[1])[0]


# ---------------------------------------------------------------------------
# CSV + plot
# ---------------------------------------------------------------------------
def write_csv(rows: List[dict], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["method", "n_tasks", "AA", "AIA", "FM", "source", "eval_date"]
    existing: List[dict] = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    existing = [
        r for r in existing
        if not any(
            r.get("method") == row["method"] and r.get("source") == row["source"]
            for row in rows
        )
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(existing + rows)


_PROTOCOL_FOOTNOTE = (
    "Protocol note: Mamba-CL trains about 10M parameters with null-space "
    "projection, while Inf-SSM trains all weights with a shared 100-way head. "
    "HippoCortex rows other than the training head are sleep-phase head copies "
    "retrained on generated features after every task, from the same backbone run."
)


def write_main_table(table_rows: List[dict], out_dir: Path) -> None:
    """
    Write results/stage1_split_cifar100/main_table.{md,csv} — the Paper 1
    comparison table: one row per method (or sleep variant), with AA, AIA, FM,
    BWT, TIL and the number of seeds averaged over.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["method", "AA", "AIA", "FM", "BWT", "TIL", "n_seeds"]

    csv_path = out_dir / "main_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table_rows)
    print(f"Saved table → {csv_path}")

    md_path = out_dir / "main_table.md"
    header = "| Method | AA | AIA | FM | BWT | TIL | #seeds |"
    sep = "|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for row in table_rows:
        lines.append(
            f"| {row['method']} | {row['AA']} | {row['AIA']} | {row['FM']} | "
            f"{row['BWT']} | {row['TIL']} | {row['n_seeds']} |"
        )
    lines.append("")
    lines.append(_PROTOCOL_FOOTNOTE)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved table → {md_path}")


def plot_acc_curves(
    method_records: List[Tuple[str, List[Tuple[int, float, float]]]],
    plot_path: Path,
) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, records in method_records:
        if not records:
            continue
        tasks = [r[0] for r in records]
        accs = [r[1] for r in records]
        ax.plot(tasks, accs, marker="o", label=method)
    ax.set_xlabel("Task")
    ax.set_ylabel("Class-incremental Accuracy (%)")
    ax.set_title("Accuracy vs Task (Split CIFAR-100)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot → {plot_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch baseline results from W&B (or log fallback) → CSV + plot."
    )
    parser.add_argument(
        "--wandb_run", action="append", dest="wandb_runs", metavar="ENTITY/PROJECT/RUN_ID",
        help="W&B run path (repeat for multiple methods, or multiple seeds of the same method)",
    )
    parser.add_argument(
        "--log", action="append", dest="logs", metavar="PATH",
        help="Training log file fallback (repeat for multiple methods)",
    )
    parser.add_argument(
        "--method", action="append", dest="methods", metavar="NAME",
        help="Method name — one per source, in order. All --wandb_run sources are paired first, then --log sources, "
             "regardless of the order typed on the command line. --method hippocortex may repeat (one per seed); "
             "each such run expands into the training head plus one row per sleep variant it logged.",
    )
    parser.add_argument(
        "--out_dir", type=Path, default=_SAVE_DIR,
        help="Output directory for baselines.csv and acc_curve.png",
    )
    parser.add_argument(
        "--table", action="store_true",
        help="Also write main_table.md and main_table.csv (AA, AIA, FM, BWT, TIL, #seeds per row)",
    )
    args = parser.parse_args()

    sources = (args.wandb_runs or []) + (args.logs or [])
    if not sources:
        parser.error("Provide at least one --wandb_run or --log argument.")
    if len(sources) != len(args.methods or []):
        parser.error("Number of sources (--wandb_run + --log) must match number of --method args.")

    # Pair each source with its method in order
    wandb_pairs = list(zip(args.wandb_runs or [], args.methods or []))
    remaining_methods = (args.methods or [])[(len(args.wandb_runs or [])):]
    log_pairs = list(zip(args.logs or [], remaining_methods))

    csv_path = args.out_dir / "baselines.csv"
    plot_path = args.out_dir / "acc_curve.png"
    heatmap_path = args.out_dir / "acc_matrix_heatmap.png"

    # label -> list of per-seed results; label_order keeps first-seen order stable
    seed_data: Dict[str, List[Dict[str, object]]] = {}
    label_sources: Dict[str, List[str]] = {}
    label_order: List[str] = []

    def _add(label: str, result: Dict[str, object], source: str) -> None:
        if label not in seed_data:
            seed_data[label] = []
            label_sources[label] = []
            label_order.append(label)
        seed_data[label].append(result)
        label_sources[label].append(source)

    for run_path, method in wandb_pairs:
        print(f"Fetching W&B run {run_path} ({method}) …")
        try:
            if method == HIPPOCORTEX_METHOD:
                per_label = fetch_hippocortex_run(run_path)
                for label, result in per_label.items():
                    _add(label, result, run_path)
            else:
                result = fetch_wandb_run(run_path, method)
                _add(method, result, run_path)
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

    for log_str, method in log_pairs:
        log_path = Path(log_str)
        if not log_path.exists():
            print(f"WARNING: log not found: {log_path} — skipping.")
            continue
        records = parse_log(log_path)
        if not records:
            print(f"WARNING: no task-result lines in {log_path} — skipping.")
            continue
        result = extract_final_metrics_from_log(records)
        _add(method, result, str(log_path))

    rows: List[dict] = []
    method_records: List[Tuple[str, List[Tuple[int, float, float]]]] = []
    table_rows: List[dict] = []
    aggregates: Dict[str, Dict[str, object]] = {}

    for label in label_order:
        agg = aggregate_seeds(seed_data[label])
        aggregates[label] = agg
        print(
            f"  {label}: AA={agg['AA']}%  AIA={agg['AIA']}  FM={agg['FM']}  "
            f"TIL={agg['TIL']}  BWT={agg['BWT']}  n_seeds={agg['n_seeds']}"
        )
        rows.append({
            "method": label,
            "n_tasks": agg["n_tasks"],
            "AA": agg["AA"],
            "AIA": agg["AIA"],
            "FM": agg["FM"],
            "source": "; ".join(label_sources[label]),
            "eval_date": str(date.today()),
        })
        method_records.append((label, agg["records"]))
        table_rows.append({
            "method": label,
            "AA": agg["AA"],
            "AIA": agg["AIA"],
            "FM": agg["FM"],
            "BWT": agg["BWT"],
            "TIL": agg["TIL"],
            "n_seeds": agg["n_seeds"],
        })

    if rows:
        write_csv(rows, csv_path)
        print(f"Saved CSV  → {csv_path}")
    if method_records:
        plot_acc_curves(method_records, plot_path)
    if args.table and table_rows:
        write_main_table(table_rows, args.out_dir)

    # Accuracy-matrix heatmap: the training head vs. the best class_lowrank_ldc* variant.
    if HIPPOCORTEX_TRAINING_LABEL in aggregates:
        ldc_label = best_ldc_label(aggregates)
        if ldc_label is not None:
            train_matrices = aggregates[HIPPOCORTEX_TRAINING_LABEL]["matrices"]
            ldc_matrices = aggregates[ldc_label]["matrices"]
            n_tasks = max(
                aggregates[HIPPOCORTEX_TRAINING_LABEL]["n_tasks"],
                aggregates[ldc_label]["n_tasks"],
            )
            if train_matrices and ldc_matrices and n_tasks:
                train_dense = mean_matrix([class_accs_to_matrix(m, n_tasks) for m in train_matrices])
                ldc_dense = mean_matrix([class_accs_to_matrix(m, n_tasks) for m in ldc_matrices])
                plot_matrix_heatmaps(
                    train_dense, HIPPOCORTEX_TRAINING_LABEL,
                    ldc_dense, ldc_label,
                    heatmap_path,
                )
        else:
            print("No class_lowrank_ldc* variant found — skipping the accuracy-matrix heatmap.")


if __name__ == "__main__":
    main()
