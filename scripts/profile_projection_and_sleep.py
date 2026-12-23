#!/usr/bin/env python3
"""
Profile the Stage 1 backbone, null-space projection and sleep replay components.

Every component is imported from the repository and used read-only, on synthetic inputs:

  backbone            parameters per selective-scan group (x_proj, A_log, A_b_log, out_proj) and
                      head; forward and feature latency per batch size (p50 / p95 / p99)
  feature projection  NullSpaceProjector per rank budget: update time, kept rank, orthogonality
  param null space    ParamNullSpace: collection and SVD time, null dimensions from the knee,
                      covariance + projector memory, update norm kept per eta
  lowrank stats       LowRankStats (the PPCA trace) per rank: bytes, covariance error, sampling
  drift map           fit_drift_map per ridge: solve time, conditioning, recovery, trace shrinkage
  sleep scaling       SleepPhase head copy + retraining time per number of seen classes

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
from torch.utils.data import DataLoader, TensorDataset

from hippocortex.cl.null_space_projector import NullSpaceProjector
from hippocortex.cl.param_null_space import ParamNullSpace, adaptive_threshold, batch_cov
from hippocortex.cl.sleep import LowRankStats, SleepPhase, fit_drift_map
from hippocortex.models.backbone import MambaBackbone, _build_vim_small
from hippocortex.models.fake_defocus import TinyDefocus

PARAM_GROUPS = ("x_proj", "A_log", "A_b_log", "out_proj", "head")  # first match wins; rest: "other"
TINY_DEFOCUS = dict(embed_dim=32, depth=2, d_inner=64, d_state=4, patch_size=16)
TINY_VIM = dict(embed_dim=32, depth=2)  # d_inner = 2 * embed_dim, as in Vim-small
VIM_SMALL = dict(depth=24, d_inner=768, directions=2)  # embed_dim 384, expand 2, two scan directions
VIM_SMALL_TOKENS = 197  # 14 x 14 patches + cls token at 224 px
FEATURE_DIM = 384  # synthetic features: Vim-small's pre-logits width
LOWRANK_RANKS = (4, 8, 16, 32, 64)
CLASS_IMAGES = 500  # training images per Split-CIFAR100 class
TASK_CLASSES = 10  # classes per task
N_TASKS = 10  # a task-0 trace goes through the drift maps of the N_TASKS - 1 later tasks
SLEEP_FEATURES_PER_CLASS = 64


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
    elif device.type == "mps":
        if not torch.backends.mps.is_available():
            raise argparse.ArgumentTypeError("MPS was requested but is not available")
    elif device.type != "cpu":
        raise argparse.ArgumentTypeError(f"unsupported device {value!r}; use cpu, cuda or mps")
    return device


# ── timing and helpers ─────────────────────────────────────────────────────────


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


# ── per-parameter projection ───────────────────────────────────────────────────


def _null_space_bytes(depth: int, d_inner: int, directions: int) -> dict[str, int]:
    """
    ParamNullSpace storage in float32: one d_inner x d_inner covariance and one projector per
    IntermReader. A block has step, B, C and A readers per scan direction and one out_proj reader.
    """
    matrices = depth * (4 * directions + 1)
    covariance = matrices * d_inner ** 2 * 4
    return {"matrices": matrices, "covariance_bytes": covariance, "total_bytes": 2 * covariance}


def _planted_knee(dim: int, rank: int, gen: torch.Generator) -> dict:
    """adaptive_threshold on the covariance of a rank-`rank` signal over a small isotropic floor."""
    x = (torch.randn(4 * dim, rank, generator=gen) @ (3 * torch.randn(rank, dim, generator=gen))
         + 0.1 * torch.randn(4 * dim, dim, generator=gen))
    null = int(adaptive_threshold(torch.linalg.svdvals(x.T @ x / len(x))).sum())
    return {"dim": dim, "smoothed": dim >= 128, "planted_rank": rank, "null_dims": null,
            "expected_null_dims": dim - rank}


def profile_param_null_space(backbone: MambaBackbone, name: str, config: dict, etas: list[float], seed: int,
                             device: torch.device, warmup: int, repeats: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    ns = ParamNullSpace(backbone.model, eta=etas[0])
    size = backbone.image_size
    images = torch.randn(16, 3, size, size, generator=gen)
    loader = DataLoader(TensorDataset(images, torch.zeros(len(images), dtype=torch.long)), batch_size=8)
    with torch.no_grad():
        backbone.extract_hidden(images[:8].to(device))  # first-call setup, outside the timed collect()
    collect_ms = _once(lambda: ns.collect(backbone, loader), device)  # adds to the covariances: once
    # update() recomputes from the covariances, so it repeats; the warmup pays scipy's lazy import
    update = _latency(ns.update, 1, 3, device)

    ratios: dict[str, list[float]] = {}
    for pname, rname in ns.readers.values():
        ratios.setdefault(rname, []).append(ns.null_dims[pname] / ns.proj[pname].shape[0])

    # one Vim-small reader: its covariance of a 224 px batch, and the SVD update() runs per matrix
    reader_input = torch.randn(8, VIM_SMALL_TOKENS, VIM_SMALL["d_inner"], generator=gen).to(device)
    cov_timing = _latency(lambda: batch_cov("interm_reader_step", reader_input), warmup, repeats, device)
    cov = batch_cov("interm_reader_step", reader_input)
    svd_timing = _latency(lambda: torch.linalg.svd(cov, full_matrices=True), warmup, repeats, device)
    vim_small = _null_space_bytes(**VIM_SMALL)

    measured_cov = sum(t.numel() * t.element_size() for t in ns.cov.values())
    measured = measured_cov + sum(t.numel() * t.element_size() for t in ns.proj.values())
    memory = {
        "Vim-small": vim_small,
        "TinyDefocus (no IntermReaders; if it had them)": _null_space_bytes(
            TINY_DEFOCUS["depth"], TINY_DEFOCUS["d_inner"], 1),
        f"{name}, analytic": _null_space_bytes(**config),
        f"{name}, measured": {"matrices": len(ns.cov), "covariance_bytes": measured_cov, "total_bytes": measured},
    }

    # Gaussian updates u: E||u P||^2 = m (k a^2 + (n - k) b^2) with P = eta N / sqrt(k) + (1 - eta) I,
    # a = 1 - eta + eta / sqrt(k) on the k null directions, b = 1 - eta on the other n - k
    updates = {n: torch.randn(p.shape, generator=gen).to(device)
               for n, p in backbone.model.named_parameters() if n in ns.side}
    actual_sq = sum(float(u.square().sum()) for u in updates.values())
    expected_sq = sum(u.numel() for u in updates.values())
    strength = []
    for eta in etas:
        ns.eta = eta
        ns.update()
        kept_sq = sum(float(ns.project(n, u).square().sum()) for n, u in updates.items())
        predicted_sq = null_sq = 0.0
        for n, u in updates.items():
            width, k = ns.proj[n].shape[0], ns.null_dims[n]
            other = u.numel() // width
            a, b = 1 - eta + eta / math.sqrt(k), 1 - eta
            null_sq += other * k * a * a
            predicted_sq += other * (k * a * a + (width - k) * b * b)
        strength.append({"eta": eta, "retained_update_norm": math.sqrt(kept_sq / actual_sq),
                         "predicted_retained_update_norm": math.sqrt(predicted_sq / expected_sq),
                         "null_space_share": null_sq / predicted_sq})

    return {"model": name, "readers": len(ns.readers), "images": len(images), "collect_ms": collect_ms,
            "update": update,
            "null_ratio_by_reader": {r: statistics.fmean(v) for r, v in sorted(ratios.items())},
            "knee_checks": [_planted_knee(VIM_SMALL["d_inner"], 96, gen), _planted_knee(64, 8, gen)],
            "vim_small_reader": {"dim": VIM_SMALL["d_inner"], "batch_cov": cov_timing, "svd": svd_timing,
                                 "matrices": vim_small["matrices"],
                                 "update_estimate_s": vim_small["matrices"] * svd_timing["p50_ms"] / 1000},
            "memory": memory, "projection_strength": strength}


# ── sleep: PPCA traces, drift map, head retraining ─────────────────────────────


def profile_lowrank_stats(seed: int, device: torch.device, warmup: int, repeats: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    x = (_features(CLASS_IMAGES, FEATURE_DIM, 24.0, gen) + 2 * torch.randn(FEATURE_DIM, generator=gen)).to(device)
    xc = x - x.mean(0)
    target = xc.T @ xc / len(x)  # what LowRankStats.update factorises (divided by N, not N - 1)
    samples = 200  # SleepPhase's samples_per_class
    rows = []
    for rank in LOWRANK_RANKS:
        stats = LowRankStats(rank)
        fit = _latency(lambda: stats.update(0, x), warmup, repeats, device)
        sample_gen = torch.Generator().manual_seed(seed)
        sample = _latency(lambda: stats.sample(0, samples, sample_gen), warmup, repeats, device)
        rows.append({"rank": rank, "bytes_per_class": stats.memory_bytes(),
                     "bytes_100_classes": 100 * stats.memory_bytes(),
                     "relative_covariance_error": float((stats.covariance(0) - target).norm() / target.norm()),
                     "fit": fit, "sample": sample})
    full = 4 * (FEATURE_DIM + FEATURE_DIM * (FEATURE_DIM + 1) // 2)  # SleepPhase.memory_bytes, class_full
    return {"feature_dim": FEATURE_DIM, "class_images": CLASS_IMAGES, "samples": samples,
            "full_covariance_bytes_per_class": full, "ranks": rows}


def profile_drift_map(ridges: list[float], seed: int, device: torch.device, warmup: int, repeats: int) -> dict:
    """
    fit_drift_map on one task's features before / after a known drift: a contraction of up to
    15% along random directions, a slight rotation, a shift and change no affine map explains.
    """
    gen = torch.Generator().manual_seed(seed)
    d, n = FEATURE_DIM, TASK_CLASSES * CLASS_IMAGES
    old = _features(n, d, 96.0, gen) + torch.randn(d, generator=gen)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen))
    a_true = (q * torch.linspace(1.0, 0.85, d)) @ q.T + 0.02 * torch.randn(d, d, generator=gen) / math.sqrt(d)
    b_true = 0.1 * torch.randn(d, generator=gen)
    new = old @ a_true + b_true + 0.02 * torch.randn(n, d, generator=gen)
    old, new, a_true, b_true = old.to(device), new.to(device), a_true.to(device), b_true.to(device)

    xc = (old - old.mean(0)).double()
    xtx = xc.T @ xc
    sigma = xtx / (n - 1)
    eye = torch.eye(d, dtype=torch.float64, device=device)
    steps = N_TASKS - 1

    def trace_ratios(a: Tensor) -> tuple[float, float]:
        """tr(A^T S A) / tr(S) after one and after `steps` pushes of the covariance S."""
        a, cov, out = a.double(), sigma, []
        for _ in range(steps):
            cov = a.T @ cov @ a
            out.append(float(torch.trace(cov) / torch.trace(sigma)))
        return out[0], out[-1]

    rows = []
    for ridge in ridges:
        timing = _latency(lambda: fit_drift_map(old, new, ridge), warmup, repeats, device)
        a, b = fit_drift_map(old, new, ridge)
        lam = ridge * xtx.diagonal().sum() / d  # fit_drift_map's scale-free ridge
        one, final = trace_ratios(a)
        rows.append({"ridge": ridge, "solve": timing, "condition_number": float(torch.linalg.cond(xtx + lam * eye)),
                     "residual_rmse": float((new - (old @ a + b)).square().mean().sqrt()),
                     "a_relative_error": float((a - a_true).norm() / a_true.norm()),
                     "b_relative_error": float((b - b_true).norm() / b_true.norm()),
                     "trace_ratio_1_step": one, "trace_ratio_final": final})
    true_one, true_final = trace_ratios(a_true)
    return {"feature_dim": d, "samples": n, "steps": steps,
            "true_map": {"trace_ratio_1_step": true_one, "trace_ratio_final": true_final}, "ridges": rows}


def profile_sleep_scaling(class_counts: list[int], quick: bool, seed: int, device: torch.device, warmup: int,
                          repeats: int) -> dict:
    """
    One SleepPhase.sleep() for the last task of `total` classes: copy its head rows, fit the new
    classes' traces, replay every seen class and retrain the head copy. Earlier tasks run untimed.
    """
    gen = torch.Generator().manual_seed(seed)
    samples, steps = (50, 50) if quick else (200, 200)  # SleepPhase's defaults: 200 and 200
    rows = []
    for total in class_counts:
        lo = total - min(TASK_CLASSES, total)
        labels = torch.arange(total).repeat_interleave(SLEEP_FEATURES_PER_CLASS)
        feats = 2 * torch.randn(total, FEATURE_DIM, generator=gen)[labels]
        feats = feats + torch.randn(len(labels), FEATURE_DIM, generator=gen)
        head = nn.Linear(FEATURE_DIM, total).to(device)
        sleep = SleepPhase(FEATURE_DIM, total, variants=("class_lowrank",), samples_per_class=samples,
                           steps=steps, seed=seed, device=device)
        if lo:
            sleep.sleep(feats[labels < lo], labels[labels < lo], head, 0, lo)
        last = labels >= lo
        timing = _latency(lambda: sleep.sleep(feats[last], labels[last], head, lo, total), warmup, repeats, device)
        rows.append({"class_count": total, "new_classes": total - lo, "replay_samples": total * samples,
                     "sleep": timing})
    return {"feature_dim": FEATURE_DIM, "variant": "class_lowrank", "samples_per_class": samples, "steps": steps,
            "class_counts": rows}


# ── report ─────────────────────────────────────────────────────────────────────


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def _ms(timing: dict, key: str = "p50_ms") -> str:
    return f"{timing[key]:.3f}"


def _markdown(report: dict) -> str:
    meta, bb, fp, pns = report["metadata"], report["backbone"], report["feature_projection"], report["param_null_space"]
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

    vim = pns["vim_small_reader"]
    out += ["## Per-parameter projection (ParamNullSpace)", "",
            f"`{pns['model']}`, random weights: {pns['readers']} readers; collect() over {pns['images']} images "
            f"{pns['collect_ms']:.1f} ms, update() (SVD + projectors) {_ms(pns['update'])} ms. One "
            f"{vim['dim']}-d Vim-small reader: batch_cov {_ms(vim['batch_cov'])} ms, SVD {_ms(vim['svd'])} ms, "
            f"so update() on all {vim['matrices']} Vim-small matrices takes about {vim['update_estimate_s']:.1f} s.",
            "", "Null directions per reader (knee of each covariance spectrum):", ""]
    out += _table(["Reader", "Null ratio"], [[r, f"{v:.3f}"] for r, v in pns["null_ratio_by_reader"].items()])
    out += ["adaptive_threshold on planted spectra:", ""]
    out += _table(["Dim", "Path", "Planted rank", "Null dims", "Expected"],
                  [[k["dim"], "smoothed" if k["smoothed"] else "raw", k["planted_rank"], k["null_dims"],
                    k["expected_null_dims"]] for k in pns["knee_checks"]])
    out += ["Memory, float32 covariances and projectors:", ""]
    out += _table(["Model", "Matrices", "Covariances (bytes)", "Total (bytes)"],
                  [[m, v["matrices"], f"{v['covariance_bytes']:,}", f"{v['total_bytes']:,}"]
                   for m, v in pns["memory"].items()])
    out += ["Projection strength, Gaussian update of every projected parameter "
            "(predicted from ||N||_F = sqrt(k)):", ""]
    out += _table(["eta", "Update norm kept", "Predicted", "Null-space share"],
                  [[f"{r['eta']:.2f}", f"{r['retained_update_norm']:.4f}", f"{r['predicted_retained_update_norm']:.4f}",
                    f"{r['null_space_share']:.4f}"] for r in pns["projection_strength"]])

    ls, dm, sl = report["lowrank_stats"], report["drift_map"], report["sleep_scaling"]
    out += ["## PPCA traces (LowRankStats)", "",
            f"{ls['class_images']} features of one {ls['feature_dim']}-d class, {ls['samples']} samples drawn; "
            f"a full covariance (class_full) is {ls['full_covariance_bytes_per_class']:,} bytes per class.", ""]
    out += _table(["Rank", "Bytes / class", "Bytes, 100 classes", "Covariance error", "fit p50", "sample p50"],
                  [[r["rank"], f"{r['bytes_per_class']:,}", f"{r['bytes_100_classes']:,}",
                    f"{r['relative_covariance_error']:.4f}", _ms(r["fit"]), _ms(r["sample"])] for r in ls["ranks"]])
    out += ["## Drift map (fit_drift_map)", "",
            f"{dm['samples']} features of one task before / after a known affine drift. Trace ratio = "
            f"tr(A^T S A) / tr(S) after one push and after {dm['steps']} (a task-0 trace in a 10-task run).", ""]
    out += _table(["Ridge", "solve p50", "Condition", "Residual RMSE", "A error", "b error", "Trace ratio, 1",
                   f"Trace ratio, {dm['steps']}"],
                  [[f"{r['ridge']:g}", _ms(r["solve"]), f"{r['condition_number']:.1f}", f"{r['residual_rmse']:.4f}",
                    f"{r['a_relative_error']:.4f}", f"{r['b_relative_error']:.4f}", f"{r['trace_ratio_1_step']:.4f}",
                    f"{r['trace_ratio_final']:.4f}"] for r in dm["ridges"]]
                  + [["true map", "", "", "", "", "", f"{dm['true_map']['trace_ratio_1_step']:.4f}",
                      f"{dm['true_map']['trace_ratio_final']:.4f}"]])
    out += ["## Sleep head retraining (SleepPhase)", "",
            f"`{sl['variant']}` on {sl['feature_dim']}-d features: one sleep() for the last task "
            f"({TASK_CLASSES} new classes), {sl['samples_per_class']} replayed samples per seen class, "
            f"{sl['steps']} Adam steps.", ""]
    out += _table(["Seen classes", "Replay samples", "sleep p50", "sleep p95", "sleep p99"],
                  [[r["class_count"], f"{r['replay_samples']:,}", _ms(r["sleep"]), _ms(r["sleep"], "p95_ms"),
                    _ms(r["sleep"], "p99_ms")] for r in sl["class_counts"]])
    return "\n".join(out)


def profile(args: argparse.Namespace) -> dict:
    device = args.device
    warmup, repeats = (2, 10) if args.quick else (5, 30)
    sleep_warmup, sleep_repeats = (1, 3) if args.quick else (1, 5)
    backbones, latency_name, reader_name = build_backbones(args)
    reader_config = (dict(depth=TINY_VIM["depth"], d_inner=2 * TINY_VIM["embed_dim"], directions=2)
                     if args.quick else VIM_SMALL)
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
        "param_null_space": profile_param_null_space(backbones[reader_name], reader_name, reader_config, args.etas,
                                                     args.seed, device, warmup, repeats),
        "lowrank_stats": profile_lowrank_stats(args.seed, device, warmup, repeats),
        "drift_map": profile_drift_map(args.ridges, args.seed, device, warmup, repeats),
        "sleep_scaling": profile_sleep_scaling(args.class_counts, args.quick, args.seed, device, sleep_warmup,
                                               sleep_repeats),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="TinyDefocus and a two-block Vim-small at 32 px: CPU, no checkpoint or dataset")
    parser.add_argument("--device", type=_device, default=torch.device("cpu"), help="cpu, cuda[:i] or mps")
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
