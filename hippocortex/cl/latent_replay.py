"""
Latent replay of HippoCortex's sleep phase: traces stored at a middle Vim block are replayed into
copies of the upper blocks and the head (hippocampus -> cortex), not only into the head.

OWNER: Hasinthaka Piyumal

Why
---
The feature-level sleep (sleep.py) can only retrain the head: the features of an old class are whatever
the current backbone makes of it, and the traces have to be moved to follow the backbone's drift. Here
the traces are taken at the input of block ``split`` (the residual stream entering it). During sleep a
copy of blocks split..depth-1 + the head is retrained on replay of every seen class, so the sleep also
consolidates the representation, as complementary learning systems theory has the hippocampus do for
the cortex. Only the lower blocks' drift reaches a stored trace (the upper blocks are retrained).

What
----
After each task (awake training done), for every class of the task, from its train images (eval
transform) through the lower blocks:

  latent_proto       mean and standard deviation of every token position of the class (two L x d tensors,
                     kept in float16) + a probabilistic PCA (rank ``rank``) of the standardised token
                     deviations, shared by all positions: a sample is mean + std * (per-token PPCA noise).
                     The per-position std matters: the class token varies far less than the patch tokens,
                     and noise of the pooled size on it moves the features of a sample far from any real
                     one. Positions are sampled independently. No image and no latent of an image is kept.
  latent_proto_head  the same trace, but only the head is retrained (the upper blocks stay the awake
                     ones): the control that isolates what retraining the blocks adds.
  latent_exemplar    ``exemplars`` real latents per class in float16 (latent replay as in Pellegrini et al.,
                     IROS 2020). It keeps compressed latents of real images, so it is a reference, not
                     HippoCortex's exemplar-free claim.

Each variant has its own copy (upper blocks + final norm + head over every class). At each sleep the
copy's upper blocks are reset to the awake model's (they carry the new task), the head rows of the new
classes are copied from the awake (training) head, and then the copy is trained for ``steps`` Adam steps
on balanced batches: classes drawn uniformly over the seen classes, a real latent of the task for a new
class, a trace sample for an old one; CE over the logits of the seen classes. Only parameters whose name
contains one of ``train_patterns`` (Mamba-CL's: x_proj, out_proj.weight, A_log, A_b_log) and the head
are trained. The awake model is never modified: its accuracy and every other sleep head stay as without
latent replay.

The model has to look like Vim (baselines/mamba-cl/utils/vim_mamba.py): patch_embed, cls_token in the
middle of the patch sequence, pos_embed, pos_drop, layers (Block(hidden, residual) -> (hidden, residual)),
norm_f, drop_path, head.

Usage
-----
    lr = LatentReplay(model, split=18, n_classes=100, variants=("latent_proto", "latent_exemplar"))
    lat, y, stats = lr.task_latents(model, loader)        # after task t, task t's images, global labels
    lr.sleep(model, lat, y, stats, train_head, lo=10 * t, hi=10 * (t + 1))
    r = lr.lower(model, images); logits = lr.logits("latent_proto", r)
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

LATENT_VARIANTS = ("latent_proto", "latent_proto_head", "latent_exemplar")
TRAIN_PATTERNS = ("x_proj", "out_proj.weight", "A_log", "A_b_log")


def trace_kind(variant: str) -> str:
    return "exemplar" if variant == "latent_exemplar" else "proto"


class ProtoTrace:
    """Per class: mean and std of every token position (float16) + PPCA of the standardised token deviations."""

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.store: dict[int, tuple[Tensor, ...]] = {}  # mean (L, d), std (L, d), U (d, k), lambda, residual

    def set(self, c: int, mean: Tensor, std: Tensor, cov: Tensor) -> None:
        """cov: covariance of (x - mean) / std over the class's images and positions (a correlation-like matrix)."""
        cov = (cov.double() + cov.double().T) / 2
        evals, evecs = torch.linalg.eigh(cov)
        k = min(self.rank, cov.shape[0])
        evals, evecs = evals.flip(0)[:k].clamp_min(0), evecs.flip(1)[:, :k]
        resid = (cov.diagonal() - (evecs ** 2 * evals).sum(1)).clamp_min(0)
        self.store[c] = (mean.half(), std.half(), evecs.float(), evals.float(), resid.float())

    def sample(self, cs: list[int], g: torch.Generator, device) -> Tensor:
        """One sequence per entry of cs: (len(cs), L, d) float32."""
        out = []
        for c in cs:
            mean, std, u, lam, resid = self.store[c]
            seq_len, d = mean.shape
            z1 = torch.randn(seq_len, len(lam), generator=g).to(device)
            z2 = torch.randn(seq_len, d, generator=g).to(device)
            z = (z1 * lam.to(device).sqrt()) @ u.to(device).T + z2 * resid.to(device).sqrt()
            out.append(mean.to(device).float() + std.to(device).float() * z)
        return torch.stack(out)

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for v in self.store.values() for t in v)

    def state_dict(self) -> dict:
        return {"rank": self.rank, "store": {c: [t.cpu() for t in v] for c, v in self.store.items()}}

    def load_state_dict(self, state: dict) -> None:
        self.rank = state["rank"]
        self.store = {int(c): tuple(v) for c, v in state["store"].items()}


class ExemplarTrace:
    """Per class: a few real latents (float16, on the CPU)."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.store: dict[int, Tensor] = {}

    def set(self, c: int, latents: Tensor, g: torch.Generator) -> None:
        idx = torch.randperm(len(latents), generator=g)[:self.n]
        self.store[c] = latents[idx].half().cpu().clone()

    def sample(self, cs: list[int], g: torch.Generator, device) -> Tensor:
        return torch.stack([self.store[c][torch.randint(len(self.store[c]), (1,), generator=g).item()] for c in cs]).to(device).float()

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.store.values())

    def state_dict(self) -> dict:
        return {"n": self.n, "store": {c: t.cpu() for c, t in self.store.items()}}

    def load_state_dict(self, state: dict) -> None:
        self.n = state["n"]
        self.store = {int(c): t for c, t in state["store"].items()}


class LatentReplay:
    """Latent traces at block ``split`` + one (upper blocks, norm, head) copy per variant; see the module docstring."""

    def __init__(
        self,
        model: nn.Module,
        split: int,
        n_classes: int,
        variants: tuple[str, ...] = ("latent_proto", "latent_proto_head"),
        rank: int = 16,
        exemplars: int = 4,
        new_per_class: int = 100,
        steps: int = 300,
        lr: float = 5e-5,
        head_lr: float = 1e-3,
        batch: int = 32,
        train_patterns: tuple[str, ...] = TRAIN_PATTERNS,
        use_amp: bool = False,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        unknown = set(variants) - set(LATENT_VARIANTS)
        if unknown:
            raise ValueError(f"unknown latent replay variants {sorted(unknown)}; choose from {LATENT_VARIANTS}")
        if not variants:
            raise ValueError("at least one latent replay variant is needed")
        depth = len(model.layers)
        if not 0 < split < depth:
            raise ValueError(f"split must be in 1..{depth - 1}, got {split}")
        self.variants, self.split, self.n_classes = tuple(variants), split, n_classes
        self.new_per_class, self.steps, self.lr, self.head_lr, self.batch = new_per_class, steps, lr, head_lr, batch
        self.train_patterns, self.use_amp = tuple(train_patterns), use_amp
        self.device = torch.device(device)
        self.g = torch.Generator().manual_seed(seed)  # CPU generator: the same draws on CPU and GPU, global RNG untouched
        d = model.head.in_features
        self.copies = nn.ModuleDict({v: nn.ModuleDict({
            "layers": copy.deepcopy(model.layers[split:]),
            "norm_f": copy.deepcopy(model.norm_f),
            "head": nn.Linear(d, n_classes),
        }) for v in self.variants}).to(self.device)
        self.copies.requires_grad_(False)
        self.copies.eval()
        self.proto = ProtoTrace(rank)
        self.exemplar = ExemplarTrace(exemplars)
        self.seen: list[int] = []

    # ------------------------------------------------------------------ the split forward

    @staticmethod
    def token_position(model: nn.Module) -> int:
        return model.patch_embed.num_patches // 2

    def lower(self, model: nn.Module, x: Tensor) -> Tensor:
        """The residual stream entering block ``split``: (B, L, d) float32 (what that block's add + norm reads)."""
        x = model.patch_embed(x)
        b, m, _ = x.shape
        tp = m // 2
        x = torch.cat((x[:, :tp], model.cls_token.expand(b, -1, -1), x[:, tp:]), dim=1)
        hidden, residual = model.pos_drop(x + model.pos_embed), None
        for layer in model.layers[:self.split]:
            hidden, residual = layer(hidden, residual)
        return hidden.float() if residual is None else residual.float() + hidden.float()

    def upper(self, part: nn.ModuleDict, r: Tensor, tp: int) -> Tensor:
        """Pre-logits features of the residual stream r through the copy's blocks and norm."""
        hidden, residual = r, None
        for layer in part["layers"]:
            hidden, residual = layer(hidden, residual)
        hidden = part["norm_f"](hidden, residual=residual, prenorm=False)
        return hidden[:, tp, :]

    # ------------------------------------------------------------------ sleep

    @torch.no_grad()
    def task_latents(self, model: nn.Module, loader) -> tuple[Tensor, Tensor, dict[int, tuple[Tensor, Tensor, Tensor]]]:
        """One pass over the task's images (loader yields (images, global labels), eval transform).

        Returns (kept latents (n, L, d) float16 on the CPU: up to new_per_class per class, their labels,
        per class (mean (L, d), std (L, d), covariance of the standardised deviations (d, d))). Mean and std come
        from every image; the standardised covariance from the kept latents. The full set is never held.
        """
        was = model.training
        model.eval()
        sums, sq, counts, kept = {}, {}, {}, {}
        for images, y in loader:
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp and self.device.type == "cuda"):
                r = self.lower(model, images.to(self.device, non_blocking=True))
            r = r.float()
            y = y.to(self.device)
            for c in y.unique().tolist():
                rc = r[y == c].double()
                n = len(rc)
                if c not in sums:
                    sums[c] = torch.zeros(rc.shape[1:], dtype=torch.float64, device=self.device)
                    sq[c] = torch.zeros(rc.shape[1:], dtype=torch.float64, device=self.device)
                    counts[c], kept[c] = 0, []
                sums[c] += rc.sum(0)
                sq[c] += rc.pow(2).sum(0)
                counts[c] += n
                room = self.new_per_class - sum(len(k) for k in kept[c])
                if room > 0:
                    kept[c].append(rc[:room].half().cpu())
        model.train(was)
        stats = {}
        for c in sums:
            mu = sums[c] / counts[c]  # (L, d)
            std = (sq[c] / counts[c] - mu ** 2).clamp_min(0).sqrt().clamp_min(1e-6)
            z = ((torch.cat(kept[c]).to(self.device).double() - mu) / std).reshape(-1, mu.shape[-1])
            stats[c] = (mu.float(), std.float(), (z.T @ z / len(z)).float())  # z has mean ~0 by construction
        classes = sorted(kept)
        lat = torch.cat([torch.cat(kept[c]) for c in classes])
        lab = torch.cat([torch.full((sum(len(k) for k in kept[c]),), c, dtype=torch.long) for c in classes])
        return lat, lab, stats

    def sleep(self, model: nn.Module, latents: Tensor, labels: Tensor, stats: dict[int, tuple[Tensor, Tensor, Tensor]],
              src_head: nn.Linear, lo: int, hi: int) -> dict[str, float]:
        """One sleep after the task with classes lo..hi-1 (latents / labels / stats from task_latents).
        src_head: the awake head (global rows); rows lo..hi-1 are copied into every copy's head. Returns the
        final replay CE per variant."""
        new = sorted(labels.unique().tolist())
        if not new or new[0] < lo or new[-1] >= hi:
            raise ValueError(f"labels must lie in [{lo}, {hi}), got {new[:3]}...{new[-3:]}")
        for c in new:
            if "latent_exemplar" in self.variants:
                self.exemplar.set(c, latents[labels == c], self.g)
            if any(trace_kind(v) == "proto" for v in self.variants):
                self.proto.set(c, *stats[c])
        old = list(self.seen)
        self.seen = sorted(set(old) | set(new))
        by_class = {c: latents[labels == c] for c in new}  # real latents of the new classes, CPU float16

        tp = self.token_position(model)
        out = {}
        for v, part in self.copies.items():
            with torch.no_grad():
                for dst, src in zip(part["layers"].parameters(), model.layers[self.split:].parameters()):
                    dst.copy_(src.to(dst))
                for dst, src in zip(part["norm_f"].parameters(), model.norm_f.parameters()):
                    dst.copy_(src.to(dst))
                part["head"].weight[lo:hi] = src_head.weight[lo:hi].to(self.device)
                part["head"].bias[lo:hi] = src_head.bias[lo:hi].to(self.device)
            out[v] = self._train(v, part, by_class, old, hi, tp)
        return out

    def _batch(self, v: str, by_class: dict[int, Tensor], old: list[int]) -> tuple[Tensor, Tensor]:
        cs = [self.seen[i] for i in torch.randint(len(self.seen), (self.batch,), generator=self.g).tolist()]
        xs = [None] * len(cs)
        for i, c in enumerate(cs):
            if c in by_class:
                xs[i] = by_class[c][torch.randint(len(by_class[c]), (1,), generator=self.g).item()].to(self.device).float()
        trace = self.exemplar if trace_kind(v) == "exemplar" else self.proto
        olds = [i for i, c in enumerate(cs) if c not in by_class]
        if olds:
            for i, x in zip(olds, trace.sample([cs[i] for i in olds], self.g, self.device)):
                xs[i] = x
        return torch.stack(xs), torch.tensor(cs, dtype=torch.long, device=self.device)

    def _train(self, v: str, part: nn.ModuleDict, by_class: dict[int, Tensor], old: list[int], hi: int, tp: int) -> float:
        blocks = [] if v == "latent_proto_head" else [
            p for n, p in part["layers"].named_parameters() if any(s in n for s in self.train_patterns)]
        for p in blocks:
            p.requires_grad_(True)
        part["head"].requires_grad_(True)
        groups = [{"params": list(part["head"].parameters()), "lr": self.head_lr}]
        if blocks:
            groups.append({"params": blocks, "lr": self.lr})
        opt = torch.optim.Adam(groups)
        # dropout / drop path off: the copy trains in eval mode (only its parameters change)
        loss = torch.zeros(())
        for _ in range(self.steps):
            x, y = self._batch(v, by_class, old)
            if blocks:
                feats = self.upper(part, x, tp)
            else:
                with torch.no_grad():
                    feats = self.upper(part, x, tp)
            loss = F.cross_entropy(part["head"](feats.float())[:, :hi], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        part.requires_grad_(False)
        return loss.item()

    # ------------------------------------------------------------------ inference / bookkeeping

    @torch.no_grad()
    def features(self, variant: str, r: Tensor, tp: int) -> Tensor:
        return self.upper(self.copies[variant], r.to(self.device), tp).float()

    @torch.no_grad()
    def logits(self, variant: str, r: Tensor, tp: int) -> Tensor:
        return self.copies[variant]["head"](self.features(variant, r, tp))

    def memory_bytes(self) -> dict[str, int]:
        """Bytes of each variant's trace (its copy of the network is not counted)."""
        return {v: (self.exemplar if trace_kind(v) == "exemplar" else self.proto).memory_bytes() for v in self.variants}

    def state_dict(self) -> dict:
        return {
            "variants": list(self.variants),
            "split": self.split,
            "copies": {k: t.cpu() for k, t in self.copies.state_dict().items()},
            "proto": self.proto.state_dict(),
            "exemplar": self.exemplar.state_dict(),
            "seen": list(self.seen),
            "rng": self.g.get_state(),
        }

    def load_state_dict(self, state: dict) -> None:
        if tuple(state["variants"]) != self.variants or state["split"] != self.split:
            raise ValueError(f"checkpoint latent replay {state['variants']} at block {state['split']} != "
                             f"{list(self.variants)} at block {self.split}")
        self.copies.load_state_dict(state["copies"])
        self.proto.load_state_dict(state["proto"])
        self.exemplar.load_state_dict(state["exemplar"])
        self.seen = list(state["seen"])
        self.g.set_state(state["rng"])
