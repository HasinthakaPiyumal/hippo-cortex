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
                 diagonal: a low-rank plus diagonal Gaussian (the main method). Close to probabilistic
                 PCA, which has one shared residual variance instead of one per feature.
                 rank 16: ~7k numbers per class, ~2.6 MB for 100 classes at 384-d.
  class_full     baseline: mean + the full class covariance, never corrected for drift. This is the classifier
                 alignment of SLCA (Zhang et al., ICCV 2023) without its logit normalisation, with the same
                 replay budget as class_lowrank. ~297 KB per class at 384-d against 28 KB for rank 16.
  class_gauss    mean + per-dimension variance (diagonal Gaussian), ~300 KB for 100 classes.
  class_cvae     the diagonal stats refined by a class-conditioned SWRGenerator (CVAE), which is
                 fine-tuned at each sleep on the new classes plus its own replay of the old ones.
  class_lowrank_sdc  class_lowrank with semantic drift compensation (Yu et al., CVPR 2020): the
                 backbone keeps changing after a class is stored, so its stored mean goes stale. At
                 each sleep the new task's images are seen by the backbone before (old_feats) and
                 after (feats) the task; their feature displacement, weighted by closeness to each
                 old class mean (Gaussian kernel), moves that mean. Still no image or feature is kept.
  class_lowrank_ldc  class_lowrank with linear drift compensation (in the spirit of LDC, Gomez-Villa
                 et al., ECCV 2024): from the same before/after pairs an affine map x -> x A + b is fitted
                 by ridge regression pulled toward the identity (directions the new task does not cover
                 stay unchanged), and each stored trace is pushed through it: the mean moves and the
                 covariance becomes A^T C A, re-factored into rank + residual diagonal. SDC only moves the
                 means; this also rotates and rescales the class shapes.
                 The map is fitted on the new task's images, whose before -> after change is mostly the new
                 classes forming clusters, not drift; pushing old covariances through it again and again
                 shrinks them (seen on the full CIFAR run). Hence three more variants:
  class_lowrank_ldc_scale   the mean goes through the map, the covariance keeps its shape and is only
                 scaled by s^2 = total variance of the task's features after / before (a global change of
                 feature scale, as from task 0 to 1, is still followed).
  class_lowrank_ldc_strong  as class_lowrank_ldc with a stronger ridge toward the identity
                 (ldc_strong_ridge), so only the dominant directions of the drift are taken from the map.
  class_lowrank_ldc_strong_scale  both.
  class_lowrank_ldc_mean    ablation: only the mean goes through the map, the covariance is kept as
                 stored (as SDC, but with the fitted map instead of the kernel-weighted shift). Against
                 class_lowrank_ldc it isolates what moving the covariance adds.
  class_lowrank_ldc_weak    as class_lowrank_ldc with a weaker ridge (ldc_weak_ridge, default 0.01), so
                 the map follows the measured drift more closely.
  class_lowrank_ldc_resid   the drift is modelled as x_new = x_old A + b + e: the covariance becomes
                 A^T C A + S_e, where S_e is the covariance of the map's residuals e on the task's images
                 (the part of the drift the affine map does not explain). A^T C A alone drops that variance,
                 which is why the drift-mapped traces end up too narrow. S_e is direction dependent, unlike
                 the single factor of _scale. No extra memory: S_e is computed from the sleep's features.
  class_lowrank_ldc_resid_half  as _resid with S_e / 2 (S_e also contains the new classes forming
                 clusters, which old classes do not share).

Synaptic downscaling (after the synaptic homeostasis hypothesis of sleep, Tononi & Cirelli 2014: waking
potentiates the synapses that were just used, sleep scales them back so no group dominates). The
newest classes come out of each sleep with larger head rows than the old ones, so the head favours
or, with drift-mapped traces that are too narrow, disfavours them. These variants replay the same
trace as their base variant into their own head copy and then rescale the rows of the seen classes
(weight and bias together, i.e. each class logit is multiplied by one factor):
  class_lowrank_wa / class_lowrank_ldc_wa   weight aligning (Zhao et al., CVPR 2020): the newest
                 task's rows are scaled by mean ||w_old|| / mean ||w_new||.
  class_lowrank_ldc_shy     every seen class row is scaled to the mean row norm (per-class
                 equalisation, the stronger form of the same idea).

Diagnostic upper bounds (they keep features, so they are not HippoCortex):
  oracle_stale   the real features of every class as they were when the class was learned.
  oracle_current the real features of every class seen so far, recomputed with the current backbone
                 (the caller passes them as ``current``). oracle_current - oracle_stale = the cost of
                 feature drift; oracle_stale - class_lowrank = the cost of the Gaussian trace.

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

# linear drift compensation variants: (which ridge, how the covariance moves)
LDC_VARIANTS = {
    "class_lowrank_ldc": ("base", "map"),
    "class_lowrank_ldc_scale": ("base", "scale"),
    "class_lowrank_ldc_strong": ("strong", "map"),
    "class_lowrank_ldc_strong_scale": ("strong", "scale"),
    "class_lowrank_ldc_mean": ("base", "mean"),
    "class_lowrank_ldc_weak": ("weak", "map"),
    "class_lowrank_ldc_resid": ("base", "resid"),
    "class_lowrank_ldc_resid_half": ("base", "resid_half"),
}
RESID_WEIGHTS = {"resid": 1.0, "resid_half": 0.5}
SLEEP_VARIANTS = ("class_lowrank", "class_full", "class_gauss", "class_cvae", "class_lowrank_sdc", *LDC_VARIANTS,
                  "oracle_stale", "oracle_current")
# synaptic downscaling variants: variant -> (the variant whose trace it replays, how the rows are rescaled)
NORM_VARIANTS = {
    "class_lowrank_wa": ("class_lowrank", "wa"),
    "class_lowrank_ldc_wa": ("class_lowrank_ldc", "wa"),
    "class_lowrank_ldc_shy": ("class_lowrank_ldc", "shy"),
}
SLEEP_VARIANTS = (*SLEEP_VARIANTS[:-2], *NORM_VARIANTS, *SLEEP_VARIANTS[-2:])
DRIFT_VARIANTS = ("class_lowrank_sdc", *LDC_VARIANTS, "class_lowrank_ldc_wa", "class_lowrank_ldc_shy")
# (need the task's features before it was trained)


def trace_of(variant: str) -> str:
    """The variant whose memory trace `variant` replays (itself, except for the downscaling variants)."""
    return NORM_VARIANTS[variant][0] if variant in NORM_VARIANTS else variant


@torch.no_grad()
def downscale(head: nn.Linear, old: list[int], new: list[int], mode: str) -> float:
    """Rescale the seen class rows of `head` (weight and bias by the same factor per class).

    mode "wa": the new rows by mean ||w_old|| / mean ||w_new||; "shy": every seen row to the mean norm.
    Returns mean ||w_new|| / mean ||w_old|| before rescaling (> 1: the head favoured the new classes).
    """
    norms = head.weight.norm(dim=1)
    ratio = (norms[new].mean() / norms[old].mean().clamp_min(1e-12)).item()
    if mode == "wa":
        rows, factor = new, 1.0 / max(ratio, 1e-12)
    elif mode == "shy":
        rows = old + new
        factor = (norms[rows].mean() / norms[rows].clamp_min(1e-12))[:, None]
    else:
        raise ValueError(f"unknown downscaling mode {mode!r}")
    head.weight[rows] *= factor
    head.bias[rows] *= factor.squeeze(-1) if torch.is_tensor(factor) else factor
    return ratio


def fit_drift_map(old: Tensor, new: Tensor, ridge: float) -> tuple[Tensor, Tensor]:
    """
    Affine map new ≈ old @ A + b by least squares with a ridge pulling A toward the identity:
        A = (Xc^T Xc + lam I)^-1 (Xc^T Yc + lam I),  b = mean(new) - mean(old) @ A,
    Xc / Yc centred, lam = ridge * trace(Xc^T Xc) / d (so ridge is scale-free).
    """
    old, new = old.double(), new.double()
    mx, my = old.mean(0), new.mean(0)
    xc, yc = old - mx, new - my
    xtx = xc.T @ xc
    d = xtx.shape[0]
    lam = ridge * xtx.diagonal().sum() / d
    eye = torch.eye(d, dtype=xtx.dtype, device=xtx.device)
    a = torch.linalg.solve(xtx + lam * eye, xc.T @ yc + lam * eye)
    return a.float(), (my - mx @ a).float()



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

    Sampling: mu + U (sqrt(lambda) * z1) + sqrt(residual) * z2, z ~ N(0, I): a low-rank plus diagonal
    Gaussian (probabilistic PCA would use one shared residual variance).
    """

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.store: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]] = {}

    def update(self, c: int, x: Tensor) -> None:
        x = x.float()
        mu = x.mean(0)
        xc = x - mu
        self._set(c, mu, xc.T @ xc / len(x))

    def covariance(self, c: int) -> Tensor:
        """The covariance the stored trace stands for: U diag(lambda) U^T + diag(residual)."""
        _, u, lam, resid = self.store[c]
        return (u * lam) @ u.T + torch.diag(resid)

    def transform(self, c: int, a: Tensor, b: Tensor, extra_cov: Tensor | None = None) -> None:
        """Push class c's trace through x -> x A + b: mean -> mu A + b, covariance -> A^T C A (+ extra_cov),
        re-factored into rank + residual diagonal."""
        mu = self.store[c][0]
        a, b = a.to(mu), b.to(mu)
        cov = a.T @ self.covariance(c) @ a
        if extra_cov is not None:
            cov = cov + extra_cov.to(cov)
        self._set(c, mu @ a + b, (cov + cov.T) / 2)

    def move(self, c: int, mu: Tensor, cov_scale: float) -> None:
        """Set class c's mean to mu and scale its covariance by cov_scale (its shape is kept)."""
        _, u, lam, resid = self.store[c]
        self.store[c] = (mu.to(u), u, lam * cov_scale, resid * cov_scale)

    def _set(self, c: int, mu: Tensor, cov: Tensor) -> None:
        evals, evecs = torch.linalg.eigh(cov)  # ascending
        k = min(self.rank, len(mu))
        # clone: a slice is a view that would keep the whole d x d eigenvector matrix in memory
        evals, evecs = evals.flip(0)[:k].clamp_min(0), evecs.flip(1)[:, :k].clone()
        resid = (cov.diagonal() - (evecs ** 2 * evals).sum(1)).clamp_min(0)
        self.store[c] = (mu, evecs, evals, resid)

    def sample(self, c: int, n: int, g: torch.Generator) -> Tensor:
        mu, u, lam, resid = self.store[c]
        z1 = torch.randn(n, len(lam), generator=g).to(mu.device)
        z2 = torch.randn(n, len(mu), generator=g).to(mu.device)
        return mu + (z1 * lam.sqrt()) @ u.T + z2 * resid.sqrt()

    def shift(self, c: int, delta: Tensor) -> None:
        """Move the stored mean of class c (drift compensation); the covariance is kept."""
        mu, u, lam, resid = self.store[c]
        self.store[c] = (mu + delta.to(mu), u, lam, resid)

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
        sdc_scale: float = 0.25,
        ldc_ridge: float = 0.1,
        ldc_strong_ridge: float = 1.0,
        ldc_weak_ridge: float = 0.01,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        unknown = set(variants) - set(SLEEP_VARIANTS)
        if unknown:
            raise ValueError(f"unknown sleep variants {sorted(unknown)}; choose from {SLEEP_VARIANTS}")
        if not variants:
            raise ValueError("at least one sleep variant is needed")
        self.variants = tuple(variants)
        self.traces = {trace_of(v) for v in self.variants}  # traces to keep (a downscaling variant uses its base's)
        self.device = torch.device(device)
        self.feature_dim, self.n_classes = feature_dim, n_classes
        self.samples_per_class, self.steps, self.lr, self.batch = samples_per_class, steps, lr, batch
        self.g = torch.Generator().manual_seed(seed)  # CPU generator: the same draws on CPU and GPU
        self.heads = nn.ModuleDict({v: nn.Linear(feature_dim, n_classes) for v in self.variants}).to(self.device)
        self.diag = DiagStats()
        self.lowrank = LowRankStats(rank)
        self.full = LowRankStats(feature_dim)  # class_full: every direction, so the covariance is exact
        self.lowrank_sdc = LowRankStats(rank)
        self.sdc_scale = sdc_scale
        self.ldc = {v: LowRankStats(rank) for v in LDC_VARIANTS if v in self.traces}
        self.ldc_ridges = {"base": ldc_ridge, "strong": ldc_strong_ridge, "weak": ldc_weak_ridge}
        self.stale: dict[int, Tensor] = {}  # oracle_stale: real features at learning time
        self._current: tuple[Tensor, Tensor] | None = None  # oracle_current, set per sleep
        self.cvae = (ClassCVAE(feature_dim, n_classes, cvae_latent_dim, cvae_lr, cvae_epochs,
                               cvae_replay_per_class, cvae_beta, batch, self.device)
                     if "class_cvae" in self.variants else None)
        self.seen: list[int] = []

    # ------------------------------------------------------------------ sleep

    def sleep(self, feats: Tensor, labels: Tensor, src_head: nn.Linear, lo: int, hi: int,
              old_feats: Tensor | None = None, current: tuple[Tensor, Tensor] | None = None) -> dict[str, float]:
        """
        One sleep after the task whose classes are lo..hi-1.

        Args:
            feats:     (N, d) real train features of the task (eval transform, no gradient).
            labels:    (N,) global class ids in [lo, hi).
            src_head:  the training head; its rows lo..hi-1 (the awake result) are copied into every
                       variant head first. It is not modified.
            old_feats: (N, d) the same images (same order) through the backbone BEFORE this task was
                       trained; needed by class_lowrank_sdc / _ldc (skipped, reported as -1, if None).
            current:   (features, labels) of every class seen so far through the current backbone;
                       needed by oracle_current.
        Returns:
            Final sleep CE per variant (before downscaling), "<variant>_norm_ratio" for the downscaling
            variants (mean new / old row norm before rescaling), plus "cvae_elbo", "sdc_shift" (mean drift norm), "ldc_fit" /
            "ldc_fit_strong" / "ldc_fit_weak" (residual of the fitted map / residual of the identity,
            < 1 when the map explains the change), "ldc_resid_ratio" (trace of the residual covariance S_e /
            mean trace of the old class traces before the move) and "ldc_scale" (the covariance scale of the _scale variants).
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
        if "class_lowrank_sdc" in self.variants and old:
            out["sdc_shift"] = self.compensate(old_feats, feats) if old_feats is not None else -1.0
        if self.ldc and old:
            out.update(self.compensate_linear(old_feats, feats) if old_feats is not None else {"ldc_fit": -1.0})
        if "oracle_current" in self.variants:
            if current is None:
                raise ValueError("oracle_current needs the current features of every seen class")
            self._current = (current[0].detach().float().to(self.device), current[1].detach().long().to(self.device))
        if self.cvae is not None:
            # the CVAE replays the old classes from the diagonal stats, so it trains before they change
            for c in new:
                self.diag.update(c, feats[labels == c])
            out["cvae_elbo"] = self.cvae.update(feats, labels, old, self.diag, self.g)
        for c in new:
            m = labels == c
            self.diag.update(c, feats[m])
            if "class_lowrank" in self.traces:
                self.lowrank.update(c, feats[m])
            if "class_full" in self.traces:
                self.full.update(c, feats[m])
            if "class_lowrank_sdc" in self.variants:
                self.lowrank_sdc.update(c, feats[m])
            for st in self.ldc.values():
                st.update(c, feats[m])
            if "oracle_stale" in self.variants:
                self.stale[c] = feats[m].clone()
        self.seen = sorted(set(old) | set(new))

        for v, head in self.heads.items():
            x, y = self.replay(trace_of(v))
            out[v] = self._train_head(head, x, y, hi)
            if v in NORM_VARIANTS and old:
                out[f"{v}_norm_ratio"] = downscale(head, old, new, NORM_VARIANTS[v][1])
        self._current = None
        return out

    @torch.no_grad()
    def compensate(self, old_feats: Tensor, new_feats: Tensor) -> float:
        """Semantic drift compensation of the class_lowrank_sdc means; returns the mean shift norm."""
        old_feats = old_feats.detach().float().to(self.device)
        new_feats = new_feats.detach().float().to(self.device)
        if old_feats.shape != new_feats.shape:
            raise ValueError(f"old_feats {tuple(old_feats.shape)} and feats {tuple(new_feats.shape)} must match")
        drift = new_feats - old_feats
        norms = []
        for c in self.seen:
            mu = self.lowrank_sdc.store[c][0]
            d2 = ((old_feats - mu) ** 2).sum(1)
            bandwidth = (d2.median() * self.sdc_scale).clamp_min(1e-8)
            w = torch.exp(-(d2 - d2.min()) / (2 * bandwidth))
            delta = (w[:, None] * drift).sum(0) / w.sum()
            self.lowrank_sdc.shift(c, delta)
            norms.append(delta.norm().item())
        return sum(norms) / max(len(norms), 1)

    @torch.no_grad()
    def compensate_linear(self, old_feats: Tensor, new_feats: Tensor) -> dict[str, float]:
        """Linear drift compensation of every class_lowrank_ldc* trace; returns the fit diagnostics."""
        old_feats = old_feats.detach().float().to(self.device)
        new_feats = new_feats.detach().float().to(self.device)
        if old_feats.shape != new_feats.shape:
            raise ValueError(f"old_feats {tuple(old_feats.shape)} and feats {tuple(new_feats.shape)} must match")
        out: dict[str, float] = {}
        base = (new_feats - old_feats).pow(2).sum().clamp_min(1e-12)
        maps = {}
        for kind in sorted({LDC_VARIANTS[v][0] for v in self.ldc}):
            a, b = fit_drift_map(old_feats, new_feats, self.ldc_ridges[kind])
            maps[kind] = (a, b)
            err = (new_feats - (old_feats @ a + b)).pow(2).sum()
            out["ldc_fit" if kind == "base" else f"ldc_fit_{kind}"] = (err / base).item()
        resid_cov = None
        if any(LDC_VARIANTS[v][1] in RESID_WEIGHTS for v in self.ldc):
            a, b = maps["base"]
            e = new_feats - (old_feats @ a + b)
            e = e - e.mean(0)
            resid_cov = e.T @ e / max(len(e) - 1, 1)
            # how wide the unexplained drift is against the mean old class trace (trace ratio)
            st = next(self.ldc[v] for v in self.ldc if LDC_VARIANTS[v][1] in RESID_WEIGHTS)
            old_tr = torch.stack([st.store[c][2].sum() + st.store[c][3].sum() for c in self.seen]).mean()  # tr(C)
            out["ldc_resid_ratio"] = (resid_cov.diagonal().sum() / old_tr.clamp_min(1e-12)).item()
        if any(LDC_VARIANTS[v][1] == "scale" for v in self.ldc):
            var = lambda x: (x - x.mean(0)).pow(2).sum()  # noqa: E731
            scale = (var(new_feats) / var(old_feats).clamp_min(1e-12)).item()
            out["ldc_scale"] = scale
        for v, st in self.ldc.items():
            kind, mode = LDC_VARIANTS[v]
            a, b = maps[kind]
            for c in self.seen:
                if mode == "map":
                    st.transform(c, a, b)
                elif mode in RESID_WEIGHTS:
                    st.transform(c, a, b, RESID_WEIGHTS[mode] * resid_cov)
                elif mode == "mean":
                    st.move(c, st.store[c][0] @ a + b, 1.0)
                else:
                    st.move(c, st.store[c][0] @ a + b, scale)
        return out

    @property
    def lowrank_ldc(self) -> LowRankStats:
        """The class_lowrank_ldc trace (the first LDC variant)."""
        return self.ldc["class_lowrank_ldc"]

    def replay(self, variant: str) -> tuple[Tensor, Tensor]:
        """Generated features and labels for every class seen so far."""
        if variant == "oracle_current":
            return self._current
        if variant == "oracle_stale":
            return (torch.cat([self.stale[c] for c in self.seen]),
                    torch.cat([torch.full((len(self.stale[c]),), c, dtype=torch.long, device=self.device)
                               for c in self.seen]))
        n, xs, ys = self.samples_per_class, [], []
        for c in self.seen:
            if variant == "class_lowrank":
                xs.append(self.lowrank.sample(c, n, self.g))
            elif variant == "class_full":
                xs.append(self.full.sample(c, n, self.g))
            elif variant == "class_lowrank_sdc":
                xs.append(self.lowrank_sdc.sample(c, n, self.g))
            elif variant in self.ldc:
                xs.append(self.ldc[variant].sample(c, n, self.g))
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
        if "class_lowrank" in self.traces:
            out["class_lowrank"] = self.lowrank.memory_bytes()
        if "class_full" in self.traces:  # float32 mean + the upper triangle of the symmetric covariance
            d = self.feature_dim
            out["class_full"] = 4 * len(self.full.store) * (d + d * (d + 1) // 2)
        if "class_gauss" in self.variants:
            out["class_gauss"] = self.diag.memory_bytes()
        if self.cvae is not None:
            out["class_cvae"] = self.diag.memory_bytes() + 4 * self.cvae.n_params()
        if "class_lowrank_sdc" in self.variants:
            out["class_lowrank_sdc"] = self.lowrank_sdc.memory_bytes()
        for v, st in self.ldc.items():
            out[v] = st.memory_bytes()
        if "oracle_stale" in self.variants:
            out["oracle_stale"] = sum(x.numel() * 2 for x in self.stale.values())  # as float16 features
        for v in NORM_VARIANTS:
            if v in self.variants:
                out[v] = out[trace_of(v)]  # the same trace; only the head is extra
        return {v: out[v] for v in self.variants if v in out}

    def state_dict(self) -> dict:
        return {
            "variants": list(self.variants),
            "heads": {k: v.cpu() for k, v in self.heads.state_dict().items()},
            "diag": self.diag.state_dict(),
            "lowrank": self.lowrank.state_dict(),
            "full": self.full.state_dict(),
            "lowrank_sdc": self.lowrank_sdc.state_dict(),
            "ldc": {v: st.state_dict() for v, st in self.ldc.items()},
            "stale": {c: x.cpu() for c, x in self.stale.items()},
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
        if "full" in state:  # not in checkpoints from before class_full
            self.full.load_state_dict(state["full"], self.device)
        if "lowrank_sdc" in state:
            self.lowrank_sdc.load_state_dict(state["lowrank_sdc"], self.device)
            self.stale = {int(c): x.to(self.device) for c, x in state["stale"].items()}
        if "ldc" in state:
            for v, st in self.ldc.items():
                st.load_state_dict(state["ldc"][v], self.device)
        elif "lowrank_ldc" in state and "class_lowrank_ldc" in self.ldc:  # checkpoints from before the variants
            self.ldc["class_lowrank_ldc"].load_state_dict(state["lowrank_ldc"], self.device)
        if self.cvae is not None:
            self.cvae.load_state_dict(state["cvae"])
        self.seen = list(state["seen"])
        self.g.set_state(state["rng"])
