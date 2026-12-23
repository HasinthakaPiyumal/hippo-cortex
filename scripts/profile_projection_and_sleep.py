#!/usr/bin/env python3
"""CPU-friendly diagnostics for Stage 1 projection and shared-head replay components."""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Callable

import torch

from hippocortex.cl.null_space_projector import NullSpaceProjector
from hippocortex.cl.param_null_space import adaptive_threshold
from hippocortex.cl.sleep import LowRankStats, fit_drift_map
from hippocortex.models.backbone import MambaBackbone
from hippocortex.models.fake_defocus import TinyDefocus


def _csv(value: str, cast: Callable[[str], object], name: str) -> list:
    try:
        result = [cast(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be comma-separated values") from exc
    if not result:
        raise argparse.ArgumentTypeError(f"{name} must contain at least one value")
    return result


def _positive_ints(value: str) -> list[int]:
    values = _csv(value, int, "integer list")
    if any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError("integer list values must be positive")
    return values


def _floats(value: str) -> list[float]:
    values = _csv(value, float, "float list")
    if any(not math.isfinite(v) for v in values):
        raise argparse.ArgumentTypeError("float list values must be finite")
    return values


def _etas(value: str) -> list[float]:
    values = _floats(value)
    if any(not 0.0 <= v <= 1.0 for v in values):
        raise argparse.ArgumentTypeError("etas must lie in [0, 1]")
    return values


def _ridges(value: str) -> list[float]:
    values = _floats(value)
    if any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError("ridges must be positive")
    return values


def _seed(value: str) -> int:
    try:
        seed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seed must be an integer") from exc
    if seed < 0:
        raise argparse.ArgumentTypeError("seed must be non-negative")
    return seed


def _device(value: str) -> torch.device:
    try:
        device = torch.device(value)
    except RuntimeError as exc:
        raise argparse.ArgumentTypeError(f"unknown device {value!r}") from exc
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise argparse.ArgumentTypeError("CUDA was requested but is not available")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise argparse.ArgumentTypeError(f"{value} does not exist ({torch.cuda.device_count()} GPUs)")
    elif device.type == "mps":
        if not torch.backends.mps.is_available():
            raise argparse.ArgumentTypeError("MPS was requested but is not available")
    elif device.type != "cpu":
        raise argparse.ArgumentTypeError(f"unsupported device {value!r}; use cpu, cuda or mps")
    return device


def _sync(device: torch.device) -> None:
    """Wait for queued kernels, so a timer measures the work and not only its launch."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _percentile(samples: list[float], q: float) -> float:
    ordered = sorted(samples)
    pos = (len(ordered) - 1) * q
    low, high = math.floor(pos), math.ceil(pos)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - pos) + ordered[high] * (pos - low)


def _latency(fn: Callable[[], object], warmup: int, repeats: int, device: torch.device) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    vals = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        _sync(device)
        vals.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": _percentile(vals, .50), "p95_ms": _percentile(vals, .95),
            "p99_ms": _percentile(vals, .99), "mean_ms": statistics.fmean(vals)}


def _memory_bytes(classes: int, dim: int, rank: int) -> int:
    # LowRankStats stores mean(d), U(d*r), eigenvalues(r), residual(d), float32.
    return classes * (2 * dim + dim * rank + rank) * 4


def _markdown(report: dict) -> str:
    rows = ["# Projection and sleep profiling", "", f"Device: `{report['metadata']['device']}`; "
            f"PyTorch: `{report['metadata']['torch']}`", "",
            f"## Forward and feature latency ({report['backbone']['variant']})", "",
            "| Batch | forward p50 (ms) | forward p95 (ms) | forward p99 (ms) | features p50 (ms) | "
            "features p95 (ms) | features p99 (ms) |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["backbone"]["latency"]:
        fwd, feat = row["forward"], row["features"]
        rows.append(f"| {row['batch_size']} | {fwd['p50_ms']:.3f} | {fwd['p95_ms']:.3f} | {fwd['p99_ms']:.3f} | "
                    f"{feat['p50_ms']:.3f} | {feat['p95_ms']:.3f} | {feat['p99_ms']:.3f} |")
    rows += ["", "## Rank and replay diagnostics", "", "| Component | Setting | Result |", "|---|---:|---:|"]
    for row in report["feature_projection"]:
        rows.append(f"| NullSpaceProjector | rank budget {row['rank_budget']} | rank {row['rank']}, "
                    f"SVD {row['svd_ms']:.3f} ms, orthogonality error {row['orthogonality_error']:.2e} |")
    for row in report["lowrank_stats"]:
        rows.append(f"| LowRankStats | rank {row['rank']} | {row['memory_bytes']} bytes, "
                    f"reconstruction error {row['relative_covariance_error']:.3f}, sampling {row['sample_ms']:.3f} ms |")
    pns = report["param_null_space"]
    rows += [f"| ParamNullSpace synthetic covariance | knee null ratio | {pns['adaptive_threshold_null_ratio']:.3f} "
             f"({pns['adaptive_threshold_null_dims']} dims) |",
             f"| ParamNullSpace synthetic covariance | covariance / SVD | {pns['synthetic_covariance_ms']:.3f} / "
             f"{pns['synthetic_covariance_svd_ms']:.3f} ms |"]
    for row in pns["projection_strength"]:
        rows.append(f"| ParamNullSpace | eta {row['eta']:.2f} | update norm retained {row['retained_update_norm']:.4f} |")
    for row in report["drift_map"]:
        rows.append(f"| fit_drift_map | ridge {row['ridge']:.2f} | {row['solve_ms']:.3f} ms, "
                    f"condition {row['condition_number']:.2f}, RMSE {row['affine_recovery_rmse']:.3e}, "
                    f"trace ratio {row['trace_width_ratio']:.3f} |")
    for row in report["sleep_head_copy"]:
        rows.append(f"| Sleep head copy + retrain | {row['class_count']} classes | "
                    f"p50 {row['copy_and_retrain_step']['p50_ms']:.3f} ms, "
                    f"p95 {row['copy_and_retrain_step']['p95_ms']:.3f} ms |")
    rows += ["", "## Parameter counts", "", "| Group | Total | Trainable |", "|---|---:|---:|"]
    for group, counts in report["backbone"]["parameters"]["by_group"].items():
        rows.append(f"| {group} | {counts['total']} | {counts['trainable']} |")
    rows.append(f"| **All parameters** | **{report['backbone']['parameters']['total']}** | "
                f"**{report['backbone']['parameters']['trainable']}** |")
    rows += ["", "The TinyDefocus quick run has no IntermReader modules. Per-parameter results below use "
             "synthetic covariances and the repository's `adaptive_threshold` rule; full-model reader "
             "collection requires a real Vim-small/De-focus checkpoint.", ""]
    return "\n".join(rows)


def profile(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    device = args.device
    image_size = 32 if args.quick else 224
    if args.quick:
        model = TinyDefocus(embed_dim=32, depth=1, d_inner=48, d_state=4, patch_size=16,
                            num_classes=max(args.class_counts)).to(device)
        backbone = MambaBackbone(model=model, image_size=32, head_mode="shared",
                                 n_classes_total=max(args.class_counts)).to(device)
    else:
        backbone = MambaBackbone(checkpoint_path=None, image_size=image_size, head_mode="shared",
                                 n_classes_total=max(args.class_counts)).to(device)
    backbone.set_task_head(max(args.class_counts))
    feature_dim = backbone.feature_dim

    warmup, repeats = (1, 3) if args.quick else (5, 30)
    breakdown = {"total": 0, "trainable": 0, "by_group": {"x_proj": {"total": 0, "trainable": 0},
                 "A_log": {"total": 0, "trainable": 0}, "A_b_log": {"total": 0, "trainable": 0},
                 "out_proj": {"total": 0, "trainable": 0}, "head": {"total": 0, "trainable": 0}}}
    for name, p in backbone.named_parameters():
        group = next((key for key in breakdown["by_group"] if key in name), None)
        breakdown["total"] += p.numel()
        breakdown["trainable"] += p.numel() if p.requires_grad else 0
        if group is not None:
            breakdown["by_group"][group]["total"] += p.numel()
            breakdown["by_group"][group]["trainable"] += p.numel() if p.requires_grad else 0
    latency = []
    backbone.eval()
    for batch in args.batch_sizes:
        images = torch.randn(batch, 3, image_size, image_size, device=device)
        with torch.no_grad():
            latency.append({"batch_size": batch,
                "forward": _latency(lambda: backbone(images), warmup, repeats, device),
                "features": _latency(lambda: backbone.extract_hidden(images), warmup, repeats, device)})

    feature_projection = []
    hidden = torch.randn(max(256, feature_dim * 2), feature_dim, device=device)
    for budget in args.ranks:
        projector = NullSpaceProjector(rank_budget=budget)
        start = time.perf_counter(); projector.update(hidden)
        svd_ms = (time.perf_counter() - start) * 1000
        u = projector._U
        err = float(torch.linalg.norm(u.T @ u - torch.eye(u.shape[1], device=device)).item()) if u is not None else 0.0
        feature_projection.append({"rank_budget": budget, "rank": projector.current_rank,
                                   "svd_ms": svd_ms, "orthogonality_error": err})

    # Use the same synthetic positive spectrum shape for knee, SVD, and eta diagnostics.
    d = max(32, feature_dim)
    cov_samples = torch.randn(max(128, d * 4), d, device=device)
    start = time.perf_counter()
    cov = cov_samples.T @ cov_samples / len(cov_samples)
    covariance_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter(); _, svals, vt = torch.linalg.svd(cov, full_matrices=True)
    svd_ms = (time.perf_counter() - start) * 1000
    knee = adaptive_threshold(svals)
    basis = vt[knee]
    null = basis.T @ basis
    null = null / torch.linalg.norm(null).clamp_min(1e-12)
    update = torch.randn(d, d, device=device)
    eta_sweep = []
    for eta in args.etas:
        pmat = eta * null + (1 - eta) * torch.eye(d, device=device)
        eta_sweep.append({"eta": eta, "retained_update_norm": float((update @ pmat).norm() / update.norm())})

    class_dim = feature_dim
    lowrank = []
    for rank in (4, 8, 16, 32, 64):
        rank = min(rank, class_dim)
        stats = LowRankStats(rank)
        samples = torch.randn(max(64, class_dim * 2), class_dim, device=device)
        start = time.perf_counter(); stats.update(0, samples)
        covariance_ms = (time.perf_counter() - start) * 1000
        reconstructed = stats.covariance(0)
        target = torch.cov(samples.T)
        error = float((reconstructed - target).norm() / target.norm())
        gen = torch.Generator().manual_seed(args.seed)
        sample_ms = _latency(lambda: stats.sample(0, 32, gen), 1, repeats, device)["p50_ms"]
        lowrank.append({"rank": rank, "memory_bytes": stats.memory_bytes(),
                        "relative_covariance_error": error, "covariance_ms": covariance_ms,
                        "sample_ms": sample_ms})

    ridge_rows = []
    old = torch.randn(max(64, d * 2), d, device=device)
    true_a = torch.eye(d, device=device) * .9 + torch.randn(d, d, device=device) * (.01 / d)
    true_b = torch.randn(d, device=device) * .1
    new = old @ true_a + true_b
    sigma = torch.cov(new.T)
    for ridge in args.ridges:
        start = time.perf_counter(); a, b = fit_drift_map(old, new, ridge)
        solve_ms = (time.perf_counter() - start) * 1000
        residual = new.double() - (old.double() @ a.double() + b.double())
        gram = (old.double() - old.double().mean(0)).T @ (old.double() - old.double().mean(0))
        condition = float(torch.linalg.cond(gram + ridge * gram.diagonal().sum() / d * torch.eye(d, device=device, dtype=torch.double)))
        trace_ratio = float(torch.trace(a.T @ sigma @ a) / torch.trace(sigma))
        ridge_rows.append({"ridge": ridge, "solve_ms": solve_ms, "condition_number": condition,
                           "affine_recovery_rmse": float(residual.square().mean().sqrt()),
                           "trace_width_ratio": trace_ratio})

    sleep_scaling = []
    for nclass in args.class_counts:
        head = torch.nn.Linear(feature_dim, nclass).to(device)
        new_head = torch.nn.Linear(feature_dim, nclass).to(device)
        optimizer = torch.optim.SGD(new_head.parameters(), lr=0.01)
        replay_feats = torch.randn(32, feature_dim, device=device)
        replay_labels = torch.randint(nclass, (32,), device=device)
        def copy_head() -> None:
            with torch.no_grad():
                new_head.weight.copy_(head.weight)
                new_head.bias.copy_(head.bias)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(new_head(replay_feats), replay_labels)
            loss.backward()
            optimizer.step()
        timing = _latency(copy_head, warmup, repeats, device)
        sleep_scaling.append({"class_count": nclass, "copy_and_retrain_step": timing})

    param_memory = {"vim_small_384_rank16_100_classes_bytes": _memory_bytes(100, 384, 16),
                    "tiny_defocus_rank16_100_classes_bytes": _memory_bytes(100, feature_dim, 16)}
    return {"metadata": {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
            "platform": platform.platform(), "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "threads": torch.get_num_threads(), "mode": "quick" if args.quick else "full", "seed": args.seed},
        "backbone": {"variant": "TinyDefocus" if args.quick else "Vim-small", "feature_dim": feature_dim, "parameters": breakdown, "latency": latency},
        "feature_projection": feature_projection,
        "param_null_space": {"synthetic_covariance_ms": covariance_ms, "synthetic_covariance_svd_ms": svd_ms,
            "adaptive_threshold_null_ratio": float(knee.float().mean()),
            "adaptive_threshold_null_dims": int(knee.sum()), "covariance_shape": list(cov.shape),
            "projection_strength": eta_sweep, "memory_estimates": param_memory,
            "limitation": "TinyDefocus has no IntermReader modules; full ParamNullSpace.collect requires the checkpointed Stage 1 backbone."},
        "lowrank_stats": lowrank, "drift_map": ridge_rows, "sleep_head_copy": sleep_scaling}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="use TinyDefocus, no checkpoint or dataset")
    parser.add_argument("--device", type=_device, default=torch.device("cpu"))
    parser.add_argument("--seed", type=_seed, default=17)
    parser.add_argument("--batch-sizes", type=_positive_ints, default=[1, 4])
    parser.add_argument("--ranks", type=_positive_ints, default=[32, 64, 128, 200])
    parser.add_argument("--etas", type=_etas, default=[.50, .65, .80, .90, .95, .99])
    parser.add_argument("--ridges", type=_ridges, default=[.01, .05, .1, .5, 1.0])
    parser.add_argument("--class-counts", type=_positive_ints, default=[10, 50, 100, 200, 250])
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    if args.out_md and args.out_json and args.out_md.resolve() == args.out_json.resolve():
        parser.error("--out-md and --out-json must be different files")
    report = profile(args)
    md = _markdown(report)
    print(md)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True); args.out_md.write_text(md + "\n", encoding="utf-8")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
