"""HippoCortex's sleep phase on Mamba-CL's original protocol (train_eval.py, separate heads concatenated at test time).

The awake phase is exactly train_eval.py's Mamba-CL: nothing here changes the model, its heads or the global
random state, so the run's own AA / FM are those of a plain Mamba-CL run. After every task:

- feature sleep (--sleep): hippocortex.cl.sleep.SleepPhase. Its source head is the task's own (separate) head,
  placed at the task's global rows (train_eval's global label = task * classes_per_task + local label).
  Drift-compensated variants also get the task's images through the backbone before the task (old_feats).
- latent replay (--latent_replay): hippocortex.cl.latent_replay.LatentReplay, traces at block --latent_split
  replayed into copies of the upper blocks + head.

Every sleep variant is evaluated on the same test images as the run itself: class-incremental accuracy over
the logits of every seen class, task-incremental accuracy within the task's own logits, and AA as train_eval
computes it (averaged over test samples), FM with misc.calc_forgetting, AIA = mean AA over tasks so far.

All DataLoaders here use their own torch.Generator, so the worker seeds do not come from the global RNG.
"""
from __future__ import annotations

import argparse
import functools
import os
import sys
from typing import Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from hippocortex.cl.latent_replay import LATENT_VARIANTS, LatentReplay  # noqa: E402
from hippocortex.cl.sleep import SLEEP_VARIANTS, SleepPhase  # noqa: E402


def str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def add_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("HippoCortex sleep (utils/hippo_sleep.py)")
    g.add_argument("--sleep", type=str2bool, default=False, help="feature sleep after every task (hippocortex/cl/sleep.py)")
    # oracle_current needs every seen class's train features at each sleep, which this harness does not pass
    g.add_argument("--sleep_variants", nargs="+", default=["class_lowrank", "class_lowrank_ldc"],
                   choices=[v for v in SLEEP_VARIANTS if v != "oracle_current"])
    g.add_argument("--sleep_rank", type=int, default=16)
    g.add_argument("--sleep_samples", type=int, default=200)
    g.add_argument("--sleep_steps", type=int, default=200)
    g.add_argument("--sleep_lr", type=float, default=1e-3)
    g.add_argument("--sleep_sdc_scale", type=float, default=0.25)
    g.add_argument("--sleep_ldc_ridge", type=float, default=0.1)
    g.add_argument("--sleep_ldc_strong_ridge", type=float, default=1.0)
    g.add_argument("--sleep_ldc_weak_ridge", type=float, default=0.01)
    g.add_argument("--latent_replay", type=str2bool, default=False, help="latent replay into the upper blocks (hippocortex/cl/latent_replay.py)")
    g.add_argument("--latent_variants", nargs="+", default=["latent_proto", "latent_proto_head"], choices=LATENT_VARIANTS)
    g.add_argument("--latent_split", type=int, default=18, help="traces are taken at the input of this block (0-based)")
    g.add_argument("--latent_rank", type=int, default=16)
    g.add_argument("--latent_exemplars", type=int, default=4, help="latent_exemplar: real latents kept per class")
    g.add_argument("--latent_new_per_class", type=int, default=100, help="real latents of each new class used at its sleep")
    g.add_argument("--latent_steps", type=int, default=300)
    g.add_argument("--latent_lr", type=float, default=5e-5, help="upper blocks")
    g.add_argument("--latent_head_lr", type=float, default=1e-3)
    g.add_argument("--latent_batch", type=int, default=32)


def run_suffix(args) -> str:
    """Added to train_eval's run name, so sleep runs do not resume from (or overwrite) plain Mamba-CL ones."""
    s = ""
    if getattr(args, "sleep", False):
        s += f"_sleep_k{args.sleep_rank}"
    if getattr(args, "latent_replay", False):
        s += f"_latent_b{args.latent_split}"
    return s


def keep_rng(fn):
    """Run fn without touching the global CPU / CUDA random state (new heads, loaders, ...), so the awake
    phase draws exactly what it would without the sleep."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            return fn(*a, **k)
    return wrapper


class FeatureNet(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: Tensor) -> Tensor:
        return self.model.encode_image(x, pre_logits=True)


def loader(dataset, batch: int, workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True,
                      generator=torch.Generator().manual_seed(0))


class HippoSleep:
    """Feature sleep and / or latent replay on top of a train_eval.py run; see the module docstring."""

    @keep_rng
    def __init__(self, args, model: nn.Module, n_classes: int, classes_per_task: int, num_tasks: int,
                 device: str | torch.device = "cuda", wrap: Callable[[nn.Module], nn.Module] | None = None) -> None:
        self.args, self.n_classes, self.cpt, self.num_tasks = args, n_classes, classes_per_task, num_tasks
        self.device = torch.device(device)
        self.wrap = wrap or (lambda m: m)
        self.use_amp = bool(getattr(args, "use_amp", False)) and self.device.type == "cuda"
        d = model.head.in_features
        self.sleep = None
        if args.sleep:
            self.sleep = SleepPhase(feature_dim=d, n_classes=n_classes, variants=tuple(args.sleep_variants),
                                    rank=args.sleep_rank, samples_per_class=args.sleep_samples, steps=args.sleep_steps,
                                    lr=args.sleep_lr, sdc_scale=args.sleep_sdc_scale, ldc_ridge=args.sleep_ldc_ridge,
                                    ldc_strong_ridge=args.sleep_ldc_strong_ridge, ldc_weak_ridge=args.sleep_ldc_weak_ridge,
                                    seed=args.seed, device=self.device)
        self.latent = None
        if args.latent_replay:
            self.latent = LatentReplay(model, split=args.latent_split, n_classes=n_classes, variants=tuple(args.latent_variants),
                                       rank=args.latent_rank, exemplars=args.latent_exemplars,
                                       new_per_class=args.latent_new_per_class, steps=args.latent_steps, lr=args.latent_lr,
                                       head_lr=args.latent_head_lr, batch=args.latent_batch, use_amp=self.use_amp,
                                       seed=args.seed, device=self.device)
        self.variants = (*(self.sleep.variants if self.sleep else ()), *(self.latent.variants if self.latent else ()))
        if not self.variants:
            raise ValueError("HippoSleep needs --sleep and / or --latent_replay")
        # per variant: class-incremental and task-incremental accuracy matrices, AA per task (sample-weighted)
        self.cil = {v: np.zeros((num_tasks, num_tasks)) for v in self.variants}
        self.til = {v: np.zeros((num_tasks, num_tasks)) for v in self.variants}
        self.aa = {v: np.zeros(num_tasks) for v in self.variants}
        self.til_aa = {v: np.zeros(num_tasks) for v in self.variants}

    @property
    def needs_old_feats(self) -> bool:
        return self.sleep is not None and any(v.startswith(("class_lowrank_sdc", "class_lowrank_ldc")) for v in self.sleep.variants)

    # ------------------------------------------------------------------ feature passes

    @keep_rng
    @torch.no_grad()
    def features(self, model: nn.Module, dataset) -> tuple[Tensor, Tensor]:
        was = model.training
        model.eval()
        fwd = self.wrap(FeatureNet(model))
        xs, ys = [], []
        for images, y in loader(dataset, self.args.eval_batch_size, self.args.eval_workers):
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                xs.append(fwd(images.to(self.device, non_blocking=True)).float())
            ys.append(y.to(self.device))
        model.train(was)
        return torch.cat(xs), torch.cat(ys)

    # ------------------------------------------------------------------ sleep

    def task_head(self, head_w: Tensor, head_b: Tensor, t: int) -> nn.Linear:
        """A head over every class whose rows of task t are the task's own (separate) head."""
        head = nn.Linear(head_w.shape[1], self.n_classes).to(self.device)
        with torch.no_grad():
            head.weight[t * self.cpt:(t + 1) * self.cpt] = head_w.to(self.device)
            head.bias[t * self.cpt:(t + 1) * self.cpt] = head_b.to(self.device)
        return head

    @keep_rng
    def run(self, model: nn.Module, t: int, train_dataset, head_w: Tensor, head_b: Tensor,
            old_feats: Tensor | None = None) -> dict[str, float]:
        """After task t. train_dataset: the task's train images, eval transform, global labels, fixed order (the same
        order old_feats was computed in)."""
        src = self.task_head(head_w, head_b, t)
        lo, hi = t * self.cpt, (t + 1) * self.cpt
        out = {}
        if self.sleep is not None:
            feats, labels = self.features(model, train_dataset)
            out.update(self.sleep.sleep(feats, labels, src, lo, hi, old_feats=old_feats))
            del feats
        if self.latent is not None:
            lat, lab, stats = self.latent.task_latents(model, loader(train_dataset, self.args.eval_batch_size, self.args.eval_workers))
            out.update(self.latent.sleep(model, lat, lab, stats, src, lo, hi))
            del lat, stats
        return out

    # ------------------------------------------------------------------ evaluation

    @keep_rng
    @torch.no_grad()
    def evaluate(self, model: nn.Module, t: int, test_datasets: list) -> dict[str, dict]:
        """test_datasets[j]: task j's test images (global labels), j = 0..t, or a callable that builds them (so only one
        task's images are in memory at a time). Fills the accuracy matrices."""
        was = model.training
        model.eval()
        hi = (t + 1) * self.cpt
        tp = LatentReplay.token_position(model) if self.latent is not None else None
        fwd = self.wrap(FeatureNet(model))
        awake = {"layers": model.layers[self.latent.split:], "norm_f": model.norm_f} if self.latent is not None else None
        n_total = 0
        cil_hits = {v: 0 for v in self.variants}
        til_hits = {v: 0 for v in self.variants}
        for j, ds in enumerate(test_datasets):
            ds = ds() if callable(ds) else ds
            c_hits, t_hits, n = {v: 0 for v in self.variants}, {v: 0 for v in self.variants}, 0
            for images, y in loader(ds, self.args.eval_batch_size, self.args.eval_workers):
                images, y = images.to(self.device, non_blocking=True), y.to(self.device)
                logits = {}
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    if self.latent is not None:
                        r = self.latent.lower(model, images)
                        feats = self.latent.upper(awake, r, tp).float()
                        for v in self.latent.variants:
                            logits[v] = self.latent.logits(v, r, tp)
                    else:
                        feats = fwd(images).float()
                if self.sleep is not None:
                    for v in self.sleep.variants:
                        logits[v] = self.sleep.logits(v, feats)
                for v, lg in logits.items():
                    lg = lg.float()[:, :hi]
                    c_hits[v] += (lg.argmax(1) == y).sum().item()
                    t_hits[v] += (lg[:, j * self.cpt:(j + 1) * self.cpt].argmax(1) + j * self.cpt == y).sum().item()
                n += len(y)
            for v in self.variants:
                self.cil[v][t, j] = c_hits[v] / n
                self.til[v][t, j] = t_hits[v] / n
                cil_hits[v] += c_hits[v]
                til_hits[v] += t_hits[v]
            n_total += n
        for v in self.variants:
            self.aa[v][t] = cil_hits[v] / n_total
            self.til_aa[v][t] = til_hits[v] / n_total
        model.train(was)
        return {v: self.summary(v, t) for v in self.variants}

    def summary(self, v: str, t: int) -> dict:
        m = self.cil[v][:t + 1, :t + 1]
        fm = 0.0 if t == 0 else float(np.mean(np.amax(m, axis=0)[:t] - m[t, :t]))
        return {"AA": float(self.aa[v][t]), "AIA": float(np.mean(self.aa[v][:t + 1])), "FM": fm,
                "TIL": float(self.til_aa[v][t]), "acc_matrix": m.tolist(), "til_matrix": self.til[v][:t + 1, :t + 1].tolist()}

    def memory_bytes(self) -> dict[str, int]:
        out = {}
        if self.sleep is not None:
            out.update(self.sleep.memory_bytes())
        if self.latent is not None:
            out.update(self.latent.memory_bytes())
        return out

    # ------------------------------------------------------------------ checkpoint

    def state_dict(self) -> dict:
        return {"variants": list(self.variants),
                "sleep": self.sleep.state_dict() if self.sleep is not None else None,
                "latent": self.latent.state_dict() if self.latent is not None else None,
                "cil": self.cil, "til": self.til, "aa": self.aa, "til_aa": self.til_aa}

    def load_state_dict(self, state: dict) -> None:
        if tuple(state["variants"]) != self.variants:
            raise ValueError(f"checkpoint sleep variants {state['variants']} != {list(self.variants)}")
        if self.sleep is not None:
            self.sleep.load_state_dict(state["sleep"])
        if self.latent is not None:
            self.latent.load_state_dict(state["latent"])
        self.cil, self.til, self.aa, self.til_aa = state["cil"], state["til"], state["aa"], state["til_aa"]
