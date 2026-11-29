"""
Sleep phase of HippoCortex: class-wise generative replay into the shared head.

OWNER: Hasinthaka Piyumal

Why
---
With one shared head whose logits are restricted to the current task during training (the
Inf-SSM protocol), the head drifts toward the newest classes. Mamba-CL keeps ~95% task-incremental
accuracy but only ~52% class-incremental: the features survive, the head does not.

What
----
After each task (awake training done), for every class of the task the sleep phase stores a
compressed memory trace of its features: no image and no feature is kept. Then, for every class
seen so far, it generates features from those traces and retrains the head rows of all seen
classes with the CE over every seen logit.

Memory traces (one per variant; each variant keeps its own copy of the head, so one run measures
all of them on the same backbone):

  class_lowrank  mean + the top ``rank`` principal directions of the class covariance + a residual
                 diagonal: probabilistic PCA, a linear-Gaussian generative model (the main method).
                 rank 16: ~7k numbers per class, ~2.6 MB for 100 classes at 384-d.
  class_gauss    mean + per-dimension variance (diagonal Gaussian), ~300 KB for 100 classes.
  class_cvae     the diagonal stats refined by a class-conditioned SWRGenerator (CVAE), which is
                 fine-tuned at each sleep on the new classes plus its own replay of the old ones.

The training head (the model's own, used by the awake phase) is never touched: its accuracy is the
"none" variant, i.e. plain Mamba-CL when the backbone is trained with null-space projection.

Usage
-----
    sleep = SleepPhase(feature_dim=384, n_classes=100, variants=("class_lowrank", "class_gauss"))
    # after task t: feats / labels = the task's train features (eval transform) and global labels
    sleep.sleep(feats, labels, model.head, lo=10 * t, hi=10 * (t + 1))
    logits = sleep.logits("class_lowrank", test_feats)
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from hippocortex.models.swr_generator import SWRGenerator

SLEEP_VARIANTS = ("class_lowrank", "class_gauss", "class_cvae")


class DiagStats:
    """Per-class mean and population variance."""

    def __init__(self) -> None:
        self.store: dict[int, tuple[Tensor, Tensor]] = {}

    def update(self, c: int, x: Tensor) -> None:
        self.store[c] = (x.mean(0), x.var(0, unbiased=False))

    def get(self, c: int) -> tuple[Tensor, Tensor]:
        return self.store[c]

    def sample(self, c: int, n: int, g: torch.Generator) -> Tensor:
        mu, var = self.store[c]
        z = torch.randn(n, len(mu), generator=g).to(mu.device)
        return mu + var.clamp_min(0).sqrt() * z

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for v in self.store.values() for t in v)

    def state_dict(self) -> dict:
        return {c: [t.cpu() for t in v] for c, v in self.store.items()}

    def load_state_dict(self, state: dict, device) -> None:
        self.store = {int(c): tuple(t.to(device) for t in v) for c, v in state.items()}


class LowRankStats:
    """Per-class mean, top-k eigenvectors / eigenvalues of the covariance, and the residual diagonal.

    Sampling: mu + U (sqrt(lambda) * z1) + sqrt(residual) * z2, z ~ N(0, I): probabilistic PCA.
    """

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.store: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]] = {}

    def update(self, c: int, x: Tensor) -> None:
        x = x.float()
        mu = x.mean(0)
        xc = x - mu
        cov = xc.T @ xc / len(x)
        evals, evecs = torch.linalg.eigh(cov)  # ascending
        k = min(self.rank, len(mu))
        evals, evecs = evals.flip(0)[:k].clamp_min(0), evecs.flip(1)[:, :k]
        resid = (cov.diagonal() - (evecs ** 2 * evals).sum(1)).clamp_min(0)
        self.store[c] = (mu, evecs, evals, resid)

    def sample(self, c: int, n: int, g: torch.Generator) -> Tensor:
        mu, u, lam, resid = self.store[c]
        z1 = torch.randn(n, len(lam), generator=g).to(mu.device)
        z2 = torch.randn(n, len(mu), generator=g).to(mu.device)
        return mu + (z1 * lam.sqrt()) @ u.T + z2 * resid.sqrt()

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for v in self.store.values() for t in v)

    def state_dict(self) -> dict:
        return {"rank": self.rank, "store": {c: [t.cpu() for t in v] for c, v in self.store.items()}}

    def load_state_dict(self, state: dict, device) -> None:
        assert state["rank"] == self.rank, f"checkpoint rank {state['rank']} != {self.rank}"
        self.store = {int(c): tuple(t.to(device) for t in v) for c, v in state["store"].items()}


class ClassCVAE:
    """SWRGenerator conditioned on the class, trained with generative replay of the old classes."""

    def __init__(self, feature_dim: int, n_classes: int, latent_dim: int, lr: float, epochs: int,
                 replay_per_class: int, beta: float, batch: int, device) -> None:
        self.gen = SWRGenerator(hidden_dim=feature_dim, latent_dim=latent_dim, n_tasks=n_classes).to(device)
        self.opt = torch.optim.Adam(self.gen.parameters(), lr=lr)
        self.epochs, self.replay_per_class, self.beta, self.batch = epochs, replay_per_class, beta, batch
        self.device = device

    @torch.no_grad()
    def sample(self, c: int, n: int, stats: DiagStats) -> Tensor:
        self.gen.eval()
        return self.gen.sample(c, n, stats.get(c), self.device)

    def update(self, x: Tensor, y: Tensor, old_classes: list[int], stats: DiagStats, g: torch.Generator) -> float:
        """Fine-tune on the new classes' real features + replay of every old class (before this update)."""
        xs, ys = [x.float()], [y]
        for c in old_classes:
            xs.append(self.sample(c, self.replay_per_class, stats))
            ys.append(torch.full((self.replay_per_class,), c, device=x.device, dtype=y.dtype))
        x, y = torch.cat(xs), torch.cat(ys)
        self.gen.train()
        last = 0.0
        for _ in range(self.epochs):
            perm = torch.randperm(len(x), generator=g).to(x.device)
            total, count = 0.0, 0
            for c in y.unique().tolist():
                idx = perm[y[perm] == c]
                for i in range(0, len(idx), self.batch):
                    h = x[idx[i:i + self.batch]]
                    recon, mu, logvar = self.gen(h, int(c))
                    loss = SWRGenerator.elbo_loss(recon, h, mu, logvar, beta=self.beta)
                    self.opt.zero_grad()
                    loss.backward()
                    self.opt.step()
                    total += loss.item() * len(h)
                    count += len(h)
            last = total / max(count, 1)
        self.gen.eval()
        return last

    def n_params(self) -> int:
        return sum(p.numel() for p in self.gen.parameters())

    def state_dict(self) -> dict:
        # deep copies: Adam's state (e.g. its step tensors) would otherwise be shared with a loader
        return copy.deepcopy({"gen": self.gen.state_dict(), "opt": self.opt.state_dict()})

    def load_state_dict(self, state: dict) -> None:
        self.gen.load_state_dict(state["gen"])
        self.opt.load_state_dict(state["opt"])


class SleepPhase:
    """Memory traces + one head copy per variant; see the module docstring."""

    def __init__(
        self,
        feature_dim: int,
        n_classes: int,
        variants: tuple[str, ...] = SLEEP_VARIANTS,
        rank: int = 16,
        samples_per_class: int = 200,
        steps: int = 200,
        lr: float = 1e-3,
        batch: int = 256,
        cvae_epochs: int = 10,
        cvae_replay_per_class: int = 100,
        cvae_latent_dim: int = 64,
        cvae_lr: float = 3e-4,
        cvae_beta: float = 1e-3,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        unknown = set(variants) - set(SLEEP_VARIANTS)
        if unknown:
            raise ValueError(f"unknown sleep variants {sorted(unknown)}; choose from {SLEEP_VARIANTS}")
        if not variants:
            raise ValueError("at least one sleep variant is needed")
        self.variants = tuple(variants)
        self.device = torch.device(device)
        self.feature_dim, self.n_classes = feature_dim, n_classes
        self.samples_per_class, self.steps, self.lr, self.batch = samples_per_class, steps, lr, batch
        self.g = torch.Generator().manual_seed(seed)  # CPU generator: the same draws on CPU and GPU
        self.heads = nn.ModuleDict({v: nn.Linear(feature_dim, n_classes) for v in self.variants}).to(self.device)
        self.diag = DiagStats()
        self.lowrank = LowRankStats(rank)
        self.cvae = (ClassCVAE(feature_dim, n_classes, cvae_latent_dim, cvae_lr, cvae_epochs,
                               cvae_replay_per_class, cvae_beta, batch, self.device)
                     if "class_cvae" in self.variants else None)
        self.seen: list[int] = []

    # ------------------------------------------------------------------ sleep

    def sleep(self, feats: Tensor, labels: Tensor, src_head: nn.Linear, lo: int, hi: int) -> dict[str, float]:
        """
        One sleep after the task whose classes are lo..hi-1.

        Args:
            feats:    (N, d) real train features of the task (eval transform, no gradient).
            labels:   (N,) global class ids in [lo, hi).
            src_head: the training head; its rows lo..hi-1 (the awake result) are copied into every
                      variant head first. It is not modified.
        Returns:
            Final sleep CE per variant (and the CVAE's last ELBO under "cvae_elbo").
        """
        feats = feats.detach().float().to(self.device)
        labels = labels.detach().long().to(self.device)
        if feats.shape[1] != self.feature_dim:
            raise ValueError(f"features have {feats.shape[1]} dims, expected {self.feature_dim}")
        new = sorted(labels.unique().tolist())
        if not new or new[0] < lo or new[-1] >= hi:
            raise ValueError(f"labels must lie in [{lo}, {hi}), got {new[:3]}...{new[-3:]}")

        with torch.no_grad():
            for head in self.heads.values():
                head.weight[lo:hi] = src_head.weight[lo:hi].to(self.device)
                head.bias[lo:hi] = src_head.bias[lo:hi].to(self.device)

        old = list(self.seen)
        out: dict[str, float] = {}
        if self.cvae is not None:
            # the CVAE replays the old classes from the diagonal stats, so it trains before they change
            for c in new:
                self.diag.update(c, feats[labels == c])
            out["cvae_elbo"] = self.cvae.update(feats, labels, old, self.diag, self.g)
        for c in new:
            m = labels == c
            self.diag.update(c, feats[m])
            if "class_lowrank" in self.variants:
                self.lowrank.update(c, feats[m])
        self.seen = sorted(set(old) | set(new))

        for v, head in self.heads.items():
            x, y = self.replay(v)
            out[v] = self._train_head(head, x, y, hi)
        return out

    def replay(self, variant: str) -> tuple[Tensor, Tensor]:
        """Generated features and labels for every class seen so far."""
        n, xs, ys = self.samples_per_class, [], []
        for c in self.seen:
            if variant == "class_lowrank":
                xs.append(self.lowrank.sample(c, n, self.g))
            elif variant == "class_gauss":
                xs.append(self.diag.sample(c, n, self.g))
            else:
                xs.append(self.cvae.sample(c, n, self.diag))
            ys.append(torch.full((n,), c, dtype=torch.long, device=self.device))
        return torch.cat(xs), torch.cat(ys)

    def _train_head(self, head: nn.Linear, x: Tensor, y: Tensor, hi: int) -> float:
        """CE over logits[:, :hi]: only rows < hi get a gradient (Adam, no weight decay, so the rest stay)."""
        opt = torch.optim.Adam(head.parameters(), lr=self.lr)
        loss = torch.zeros(())
        for _ in range(self.steps):
            idx = torch.randint(0, len(x), (min(self.batch, len(x)),), generator=self.g).to(self.device)
            loss = F.cross_entropy(head(x[idx])[:, :hi], y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return loss.item()

    # ------------------------------------------------------------------ inference / bookkeeping

    @torch.no_grad()
    def logits(self, variant: str, feats: Tensor) -> Tensor:
        return self.heads[variant](feats.float().to(self.device))

    def memory_bytes(self) -> dict[str, int]:
        """Bytes of each variant's memory trace (the head itself is not counted)."""
        out = {}
        if "class_lowrank" in self.variants:
            out["class_lowrank"] = self.lowrank.memory_bytes()
        if "class_gauss" in self.variants:
            out["class_gauss"] = self.diag.memory_bytes()
        if self.cvae is not None:
            out["class_cvae"] = self.diag.memory_bytes() + 4 * self.cvae.n_params()
        return out

    def state_dict(self) -> dict:
        return {
            "variants": list(self.variants),
            "heads": {k: v.cpu() for k, v in self.heads.state_dict().items()},
            "diag": self.diag.state_dict(),
            "lowrank": self.lowrank.state_dict(),
            "cvae": self.cvae.state_dict() if self.cvae is not None else None,
            "seen": list(self.seen),
            "rng": self.g.get_state(),
        }

    def load_state_dict(self, state: dict) -> None:
        if tuple(state["variants"]) != self.variants:
            raise ValueError(f"checkpoint sleep variants {state['variants']} != {list(self.variants)}")
        self.heads.load_state_dict(state["heads"])
        self.diag.load_state_dict(state["diag"], self.device)
        self.lowrank.load_state_dict(state["lowrank"], self.device)
        if self.cvae is not None:
            self.cvae.load_state_dict(state["cvae"])
        self.seen = list(state["seen"])
        self.g.set_state(state["rng"])
