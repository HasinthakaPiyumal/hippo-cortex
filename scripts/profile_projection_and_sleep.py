#!/usr/bin/env python3
"""
Profile the Stage 1 backbone, null-space projection and sleep replay components.

Every component is imported from the repository and used read-only, on synthetic inputs:

  backbone            parameters per selective-scan group (x_proj, A_log, A_b_log, out_proj) and
                      head; forward and feature latency per batch size (p50 / p95 / p99)
  feature projection  NullSpaceProjector per rank budget: update time, kept rank, orthogonality

--quick needs no dataset, checkpoint or GPU. Its backbone is TinyDefocus, which has no
IntermReaders, so ParamNullSpace runs on a two-block, 32-d Vim-small instead. Without --quick
both are one randomly initialised Vim-small at 224 px, which is slow on CPU. Synthetic features
are 384-d (Vim-small's width) in both modes.

    python scripts/profile_projection_and_sleep.py --quick --out-md profile.md --out-json profile.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor, nn

from hippocortex.cl.null_space_projector import NullSpaceProjector
from hippocortex.models.backbone import MambaBackbone, _build_vim_small
from hippocortex.models.fake_defocus import TinyDefocus

PARAM_GROUPS = ("x_proj", "A_log", "A_b_log", "out_proj", "head")  # first match wins; rest: "other"
TINY_DEFOCUS = dict(embed_dim=32, depth=2, d_inner=64, d_state=4, patch_size=16)
TINY_VIM = dict(embed_dim=32, depth=2)  # d_inner = 2 * embed_dim, as in Vim-small
FEATURE_DIM = 384  # synthetic features: Vim-small's pre-logits width


# ── arguments ──────────────────────────────────────────────────────────────────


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
    elif device.type != "cpu":
        # MPS has no SVD / QR / eigh kernels, which every projection and trace section needs
        raise argparse.ArgumentTypeError(f"unsupported device {value!r}; use cpu or cuda[:i]")
    return device


# ── timing and helpers ─────────────────────────────────────────────────────────


def _sync(device: torch.device) -> None:
    """Wait for queued kernels, so a timer measures the work and not only its launch."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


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
            "p99_ms": _percentile(vals, .99), "mean_ms": statistics.fmean(vals), "repeats": repeats}


def _once(fn: Callable[[], object], device: torch.device) -> float:
    """Milliseconds of one call, for steps that change state or are too slow to repeat."""
    _sync(device)
    start = time.perf_counter()
    fn()
    _sync(device)
    return (time.perf_counter() - start) * 1000


def _features(n: int, d: int, decay: float, gen: torch.Generator) -> Tensor:
    """n samples in d dims; the k-th principal direction has standard deviation exp(-k / decay)."""
    basis, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
    scale = torch.exp(-torch.arange(d, dtype=torch.float32) / decay)
    return (torch.randn(n, d, generator=gen) * scale) @ basis.T


# ── backbone ───────────────────────────────────────────────────────────────────


def build_backbones(args: argparse.Namespace) -> tuple[dict[str, MambaBackbone], str, str]:
    """The backbones by name, the one timed for latency and the one ParamNullSpace runs on."""
    n_classes = max(args.class_counts)
    torch.manual_seed(args.seed)
    if args.quick:
        latency_name, reader_name = "TinyDefocus", "Vim-small (2 blocks, 32-d)"
        backbones = {
            latency_name: MambaBackbone(model=TinyDefocus(**TINY_DEFOCUS, num_classes=n_classes),
                                        image_size=32, head_mode="shared", n_classes_total=n_classes),
            reader_name: MambaBackbone(model=_build_vim_small(None, num_classes=n_classes, img_size=32, **TINY_VIM),
                                       image_size=32, head_mode="shared", n_classes_total=n_classes),
        }
    else:
        latency_name = reader_name = "Vim-small"
        backbones = {latency_name: MambaBackbone(checkpoint_path=None, image_size=224, head_mode="shared",
                                                 n_classes_total=n_classes)}
    for backbone in backbones.values():
        backbone.set_task_head(n_classes)
        backbone.to(args.device).eval()
    return backbones, latency_name, reader_name


def _parameter_breakdown(module: nn.Module) -> dict:
    groups = {g: {"total": 0, "trainable": 0} for g in (*PARAM_GROUPS, "other")}
    for name, p in module.named_parameters():
        group = groups[next((g for g in PARAM_GROUPS if g in name), "other")]
        group["total"] += p.numel()
        group["trainable"] += p.numel() if p.requires_grad else 0
    return {"total": sum(g["total"] for g in groups.values()),
            "trainable": sum(g["trainable"] for g in groups.values()), "by_group": groups}


def profile_backbone(backbones: dict[str, MambaBackbone], latency_name: str, batch_sizes: list[int],
                     device: torch.device, warmup: int, repeats: int) -> dict:
    backbone = backbones[latency_name]
    size = backbone.image_size
    latency = []
    with torch.inference_mode():
        for batch in batch_sizes:
            images = torch.randn(batch, 3, size, size, device=device)
            latency.append({"batch_size": batch,
                            "forward": _latency(lambda: backbone(images), warmup, repeats, device),
                            "features": _latency(lambda: backbone.extract_hidden(images), warmup, repeats, device)})
    return {"latency_model": latency_name, "image_size": size, "latency": latency,
            "models": {name: {"feature_dim": b.feature_dim, "parameters": _parameter_breakdown(b)}
                       for name, b in backbones.items()}}


# ── feature-level projection ───────────────────────────────────────────────────


def profile_feature_projection(budgets: list[int], seed: int, device: torch.device, warmup: int,
                               repeats: int) -> dict:
    """NullSpaceProjector.update on features whose 99% energy rank (its own rule) is ~160."""
    gen = torch.Generator().manual_seed(seed)
    hidden = _features(2 * FEATURE_DIM, FEATURE_DIM, 70.0, gen).to(device)
    energy = torch.linalg.svdvals(hidden).square()
    energy_rank = int((energy.cumsum(0) / energy.sum() < 0.99).sum()) + 1
    grads = torch.randn(64, FEATURE_DIM, generator=gen).to(device)
    rows = []
    for budget in budgets:
        timing = _latency(lambda: NullSpaceProjector(rank_budget=budget).update(hidden), warmup, repeats, device)
        projector = NullSpaceProjector(rank_budget=budget)
        projector.update(hidden)
        u = projector._U
        eye = torch.eye(u.shape[1], device=device, dtype=u.dtype)
        rows.append({"rank_budget": budget, "rank": projector.current_rank, "update": timing,
                     "energy_kept": float((hidden @ u).square().sum() / hidden.square().sum()),
                     "orthogonality_error": float(torch.linalg.norm(u.T @ u - eye)),
                     "protected_residual": float((projector.project(grads) @ u).norm() / grads.norm())})
    return {"feature_dim": FEATURE_DIM, "samples": len(hidden), "energy_rank_99": energy_rank, "budgets": rows}


# ── report ─────────────────────────────────────────────────────────────────────


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def _ms(timing: dict, key: str = "p50_ms") -> str:
    return f"{timing[key]:.3f}"


def _markdown(report: dict) -> str:
    meta, bb, fp = report["metadata"], report["backbone"], report["feature_projection"]
    out = ["# Projection and sleep profiling", "",
           f"`{meta['mode']}` mode on `{meta['device']}` ({meta['device_name']}, {meta['threads']} threads), "
           f"PyTorch {meta['torch']}, seed {meta['seed']}. Times in ms; synthetic features are "
           f"{meta['synthetic_feature_dim']}-d.", "", "## Backbone", ""]
    out += _table(["Model", "Group", "Total", "Trainable"],
                  [[name, group, f"{c['total']:,}", f"{c['trainable']:,}"]
                   for name, m in bb["models"].items()
                   for group, c in [*m["parameters"]["by_group"].items(), ("**all**", m["parameters"])]])
    out += [f"Latency of `{bb['latency_model']}` at {bb['image_size']} px:", ""]
    out += _table(["Batch", "forward p50", "forward p95", "forward p99", "features p50", "features p95",
                   "features p99"],
                  [[r["batch_size"], *(_ms(r[k], p) for k in ("forward", "features")
                                       for p in ("p50_ms", "p95_ms", "p99_ms"))] for r in bb["latency"]])

    out += ["## Feature-level projection (NullSpaceProjector)", "",
            f"{fp['samples']} samples of {fp['feature_dim']}-d features; the 99% energy rule asks for "
            f"{fp['energy_rank_99']} directions before the rank budget clips them.", ""]
    out += _table(["Rank budget", "Kept rank", "Energy kept", "update p50", "update p95", "Orthogonality error",
                   "Protected residual"],
                  [[r["rank_budget"], r["rank"], f"{r['energy_kept']:.4f}", _ms(r["update"]),
                    _ms(r["update"], "p95_ms"), f"{r['orthogonality_error']:.2e}", f"{r['protected_residual']:.2e}"]
                   for r in fp["budgets"]])
    return "\n".join(out)


def profile(args: argparse.Namespace) -> dict:
    device = args.device
    warmup, repeats = (2, 10) if args.quick else (5, 30)
    backbones, latency_name, _reader_name = build_backbones(args)
    return {
        "metadata": {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                     "mode": "quick" if args.quick else "full", "seed": args.seed, "torch": torch.__version__,
                     "cuda": torch.version.cuda, "python": platform.python_version(),
                     "platform": platform.platform(), "device": str(device),
                     "device_name": torch.cuda.get_device_name(device) if device.type == "cuda"
                     else platform.processor() or platform.machine(),
                     "threads": torch.get_num_threads(), "warmup": warmup, "repeats": repeats,
                     "synthetic_feature_dim": FEATURE_DIM},
        "backbone": profile_backbone(backbones, latency_name, args.batch_sizes, device, warmup, repeats),
        "feature_projection": profile_feature_projection(args.ranks, args.seed, device, warmup, repeats),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="TinyDefocus and a two-block Vim-small at 32 px: CPU, no checkpoint or dataset")
    parser.add_argument("--device", type=_device, default=torch.device("cpu"), help="cpu or cuda[:i]")
    parser.add_argument("--seed", type=_seed, default=17)
    parser.add_argument("--batch-sizes", type=_positive_ints, default=[1, 4], help="latency batch sizes")
    parser.add_argument("--ranks", type=_positive_ints, default=[32, 64, 128, 200],
                        help="NullSpaceProjector rank budgets")
    parser.add_argument("--etas", type=_etas, default=[.50, .65, .80, .90, .95, .99],
                        help="ParamNullSpace projection strengths, in [0, 1]")
    parser.add_argument("--ridges", type=_ridges, default=[.01, .05, .1, .5, 1.0], help="fit_drift_map ridges")
    parser.add_argument("--class-counts", type=_positive_ints, default=[10, 50, 100, 200, 250],
                        help="seen classes for the sleep benchmark; the largest sizes the shared head")
    parser.add_argument("--out-md", type=Path, help="write the Markdown summary here")
    parser.add_argument("--out-json", type=Path, help="write the full JSON report here")
    args = parser.parse_args()
    if args.out_md and args.out_json and args.out_md.resolve() == args.out_json.resolve():
        parser.error("--out-md and --out-json must be different files")
    report = profile(args)
    md = _markdown(report)
    print(md)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
